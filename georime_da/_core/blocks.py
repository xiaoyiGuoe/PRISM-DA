# Inference-only extract. Origin: GeoRIME-DA v6 models/blocks.py
"""Building blocks used by OADAF-IFNet v2.

The code intentionally depends only on PyTorch.  In particular, it does not
depend on timm or the exported FourCastNet project, so the fusion model can be
trained independently after the observation innovations have been prepared.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _group_count(channels: int, maximum: int = 8) -> int:
    """Return the largest useful GroupNorm group count dividing channels."""

    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class DropPath(nn.Module):
    """Per-sample stochastic depth."""

    def __init__(self, probability: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= probability < 1.0:
            raise ValueError("drop-path probability must be in [0, 1).")
        self.probability = probability

    def forward(self, x: Tensor) -> Tensor:
        if self.probability == 0.0 or not self.training:
            return x
        keep_probability = 1.0 - self.probability
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        keep = x.new_empty(shape).bernoulli_(keep_probability)
        return x * keep / keep_probability


class ConvNeXtBlock(nn.Module):
    """A compact ConvNeXt block operating on ``B x C x H x W`` tensors."""

    def __init__(
        self,
        channels: int,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
        layer_scale_init: float = 1.0e-6,
    ) -> None:
        super().__init__()
        hidden = int(channels * mlp_ratio)
        self.depthwise = nn.Conv2d(
            channels, channels, kernel_size=7, padding=3, groups=channels
        )
        self.norm = nn.LayerNorm(channels, eps=1.0e-6)
        self.expand = nn.Linear(channels, hidden)
        self.activation = nn.GELU()
        self.project = nn.Linear(hidden, channels)
        self.layer_scale = nn.Parameter(layer_scale_init * torch.ones(channels))
        self.drop_path = DropPath(drop_path)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.depthwise(x).permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.expand(x)
        x = self.activation(x)
        x = self.project(x)
        x = x * self.layer_scale
        x = x.permute(0, 3, 1, 2).contiguous()
        return residual + self.drop_path(x)


class TokenMLP(nn.Module):
    def __init__(self, channels: int, ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        hidden = int(channels * ratio)
        self.layers = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, channels),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


def window_partition(x: Tensor, window_size: int) -> Tensor:
    """Partition a ``B x H x W x C`` tensor into window token sequences."""

    batch, height, width, channels = x.shape
    if height % window_size or width % window_size:
        raise ValueError(
            f"feature map {(height, width)} is not divisible by window "
            f"size {window_size}."
        )
    x = x.view(
        batch,
        height // window_size,
        window_size,
        width // window_size,
        window_size,
        channels,
    )
    return (
        x.permute(0, 1, 3, 2, 4, 5)
        .contiguous()
        .view(-1, window_size * window_size, channels)
    )


def window_unpartition(
    windows: Tensor,
    window_size: int,
    resolution: Tuple[int, int],
    batch: int,
) -> Tensor:
    """Reverse :func:`window_partition`."""

    height, width = resolution
    channels = windows.shape[-1]
    x = windows.view(
        batch,
        height // window_size,
        width // window_size,
        window_size,
        window_size,
        channels,
    )
    return (
        x.permute(0, 1, 3, 2, 4, 5)
        .contiguous()
        .view(batch, height, width, channels)
    )


def _relative_position_index(window_size: int) -> Tensor:
    coordinates = torch.stack(
        torch.meshgrid(
            torch.arange(window_size),
            torch.arange(window_size),
            indexing="ij",
        )
    )
    flat = coordinates.flatten(1)
    relative = flat[:, :, None] - flat[:, None, :]
    relative = relative.permute(1, 2, 0).contiguous()
    relative[:, :, 0] += window_size - 1
    relative[:, :, 1] += window_size - 1
    relative[:, :, 0] *= 2 * window_size - 1
    return relative.sum(-1)


class RelativePositionBias(nn.Module):
    def __init__(self, window_size: int, heads: int) -> None:
        super().__init__()
        entries = (2 * window_size - 1) ** 2
        self.window_size = window_size
        self.heads = heads
        self.table = nn.Parameter(torch.zeros(entries, heads))
        self.register_buffer(
            "index", _relative_position_index(window_size), persistent=False
        )
        nn.init.trunc_normal_(self.table, std=0.02)

    def forward(self) -> Tensor:
        tokens = self.window_size * self.window_size
        bias = self.table[self.index.reshape(-1)]
        return bias.view(tokens, tokens, self.heads).permute(2, 0, 1)


def _stable_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    scale: float,
    relative_bias: Tensor,
    dropout: nn.Dropout,
    window_mask: Optional[Tensor] = None,
    key_validity: Optional[Tensor] = None,
) -> Tensor:
    """Scaled dot-product attention with relative bias and validity priors."""

    # Keep both attention contractions in FP32.  DTK 25.04 can produce a
    # handful of non-finite K/V projection gradients when the QK and P@V
    # batched matrix multiplications run in BF16 (observed at the deepest
    # 10x10, 512-channel fusion level).  Softmax was already promoted to
    # FP32, but promoting only softmax is insufficient because both adjacent
    # matrix-multiplication backward kernels still receive BF16 operands.
    # Casting the result back preserves the mixed-precision interface and the
    # model/state-dict contract while making the sensitive attention core use
    # stable accumulation on CUDA and DCU builds.
    output_dtype = query.dtype
    query_float = query.float()
    key_float = key.float()
    value_float = value.float()

    scores = (query_float * scale) @ key_float.transpose(-2, -1)
    scores = scores + relative_bias.unsqueeze(0).float()

    if window_mask is not None:
        windows_per_sample = window_mask.shape[0]
        batch = scores.shape[0] // windows_per_sample
        scores = scores.view(
            batch,
            windows_per_sample,
            scores.shape[1],
            scores.shape[2],
            scores.shape[3],
        )
        scores = scores + window_mask[None, :, None].float()
        scores = scores.view(-1, scores.shape[2], scores.shape[3], scores.shape[4])

    if key_validity is not None:
        # A fractional validity value acts as a soft prior. Fully missing source
        # windows are later suppressed by the source-fusion gate.
        validity_bias = torch.log(key_validity.float().clamp_min(1.0e-6))
        scores = scores + validity_bias[:, None, None, :]

    probabilities = F.softmax(scores, dim=-1)
    probabilities = dropout(probabilities)
    return (probabilities @ value_float).to(dtype=output_dtype)


class WindowSelfAttention(nn.Module):
    def __init__(
        self,
        channels: int,
        heads: int,
        window_size: int,
        input_resolution: Tuple[int, int],
        shift_size: int = 0,
        attention_dropout: float = 0.0,
        projection_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if channels % heads:
            raise ValueError(f"channels={channels} must be divisible by heads={heads}.")
        if not 0 <= shift_size < window_size:
            raise ValueError("shift_size must be smaller than window_size.")
        self.channels = channels
        self.heads = heads
        self.window_size = window_size
        self.input_resolution = input_resolution
        self.shift_size = shift_size
        self.head_channels = channels // heads
        self.scale = self.head_channels**-0.5
        self.qkv = nn.Linear(channels, channels * 3)
        self.projection = nn.Linear(channels, channels)
        self.attention_dropout = nn.Dropout(attention_dropout)
        self.projection_dropout = nn.Dropout(projection_dropout)
        self.relative_bias = RelativePositionBias(window_size, heads)
        self.register_buffer(
            "window_mask", self._make_shift_mask(), persistent=False
        )

    def _make_shift_mask(self) -> Optional[Tensor]:
        if self.shift_size == 0:
            return None
        height, width = self.input_resolution
        mask = torch.zeros((1, height, width, 1))
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = h_slices
        region = 0
        for h_slice in h_slices:
            for w_slice in w_slices:
                mask[:, h_slice, w_slice, :] = region
                region += 1
        windows = window_partition(mask, self.window_size).squeeze(-1)
        difference = windows[:, None, :] - windows[:, :, None]
        return difference.masked_fill(difference != 0, -100.0).masked_fill(
            difference == 0, 0.0
        )

    def forward(self, x: Tensor) -> Tensor:
        batch, height, width, channels = x.shape
        if (height, width) != self.input_resolution:
            raise ValueError(
                f"expected resolution {self.input_resolution}, got {(height, width)}."
            )
        if self.shift_size:
            x = torch.roll(
                x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2)
            )

        windows = window_partition(x, self.window_size)
        window_batch, tokens, _ = windows.shape
        qkv = self.qkv(windows).reshape(
            window_batch, tokens, 3, self.heads, self.head_channels
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        attended = _stable_attention(
            qkv[0],
            qkv[1],
            qkv[2],
            self.scale,
            self.relative_bias(),
            self.attention_dropout,
            window_mask=self.window_mask,
        )
        attended = attended.transpose(1, 2).reshape(window_batch, tokens, channels)
        attended = self.projection_dropout(self.projection(attended))
        x = window_unpartition(
            attended, self.window_size, self.input_resolution, batch
        )
        if self.shift_size:
            x = torch.roll(x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        return x


class WindowTransformerBlock(nn.Module):
    """Swin-style local transformer block with optional shifted windows."""

    def __init__(
        self,
        channels: int,
        heads: int,
        window_size: int,
        input_resolution: Tuple[int, int],
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(channels, eps=1.0e-6)
        self.attention = WindowSelfAttention(
            channels=channels,
            heads=heads,
            window_size=window_size,
            input_resolution=input_resolution,
            shift_size=shift_size,
            attention_dropout=attention_dropout,
            projection_dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(channels, eps=1.0e-6)
        self.mlp = TokenMLP(channels, ratio=mlp_ratio, dropout=dropout)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: Tensor) -> Tensor:
        x = x.permute(0, 2, 3, 1)
        x = x + self.drop_path(self.attention(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x.permute(0, 3, 1, 2).contiguous()


class WindowCrossAttention(nn.Module):
    """Windowed attention using the background as query and one source as K/V."""

    def __init__(
        self,
        channels: int,
        heads: int,
        window_size: int,
        input_resolution: Tuple[int, int],
        attention_dropout: float = 0.0,
        projection_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if channels % heads:
            raise ValueError(f"channels={channels} must be divisible by heads={heads}.")
        self.channels = channels
        self.heads = heads
        self.window_size = window_size
        self.input_resolution = input_resolution
        self.head_channels = channels // heads
        self.scale = self.head_channels**-0.5
        self.query_norm = nn.LayerNorm(channels, eps=1.0e-6)
        self.context_norm = nn.LayerNorm(channels, eps=1.0e-6)
        self.query_projection = nn.Linear(channels, channels)
        self.key_value_projection = nn.Linear(channels, channels * 2)
        self.output_projection = nn.Linear(channels, channels)
        self.attention_dropout = nn.Dropout(attention_dropout)
        self.projection_dropout = nn.Dropout(projection_dropout)
        self.relative_bias = RelativePositionBias(window_size, heads)

    def forward(
        self,
        query_feature: Tensor,
        context_feature: Tensor,
        key_validity: Optional[Tensor] = None,
    ) -> Tensor:
        batch, channels, height, width = query_feature.shape
        if query_feature.shape != context_feature.shape:
            raise ValueError(
                "query and context features must have identical shapes, got "
                f"{tuple(query_feature.shape)} and {tuple(context_feature.shape)}."
            )
        if (height, width) != self.input_resolution:
            raise ValueError(
                f"expected resolution {self.input_resolution}, got {(height, width)}."
            )
        output_dtype = query_feature.dtype

        # The DTK 25.04 BF16 GEMM selected for the deepest cross-attention
        # key/value projection (400x512 @ 512x1024 for batch size four) can
        # produce non-finite weight gradients and, on another run, an HSA
        # invalid-address VM fault.  Disabling autocast for the complete
        # cross-attention projection path prevents that vendor kernel from
        # being selected.  The module still returns the incoming mixed-
        # precision dtype, so surrounding layers and the state-dict contract
        # are unchanged.
        with torch.autocast(device_type=query_feature.device.type, enabled=False):
            query = self.query_norm(
                query_feature.float().permute(0, 2, 3, 1)
            )
            context = self.context_norm(
                context_feature.float().permute(0, 2, 3, 1)
            )
            query_windows = window_partition(query, self.window_size)
            context_windows = window_partition(context, self.window_size)
            window_batch, tokens, _ = query_windows.shape

            query = self.query_projection(query_windows).reshape(
                window_batch, tokens, self.heads, self.head_channels
            )
            query = query.permute(0, 2, 1, 3)
            key_value = self.key_value_projection(context_windows).reshape(
                window_batch, tokens, 2, self.heads, self.head_channels
            )
            key_value = key_value.permute(2, 0, 3, 1, 4)

            validity_windows = None
            if key_validity is not None:
                if key_validity.shape != (batch, 1, height, width):
                    raise ValueError(
                        "key_validity must have shape "
                        f"{(batch, 1, height, width)}, got "
                        f"{tuple(key_validity.shape)}."
                    )
                validity = key_validity.float().permute(0, 2, 3, 1)
                validity_windows = window_partition(
                    validity, self.window_size
                ).squeeze(-1)

            attended = _stable_attention(
                query,
                key_value[0],
                key_value[1],
                self.scale,
                self.relative_bias(),
                self.attention_dropout,
                key_validity=validity_windows,
            )
            attended = attended.transpose(1, 2).reshape(
                window_batch, tokens, channels
            )
            attended = self.projection_dropout(
                self.output_projection(attended)
            )
            attended = window_unpartition(
                attended, self.window_size, self.input_resolution, batch
            )
        return attended.permute(0, 3, 1, 2).to(
            dtype=output_dtype
        ).contiguous()


class MaskAwareStem(nn.Module):
    """Two-convolution stem with an optional learned validity-mask embedding."""

    def __init__(self, in_channels: int, out_channels: int, use_mask: bool) -> None:
        super().__init__()
        self.use_mask = use_mask
        self.value_projection = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, padding=1, bias=not use_mask
        )
        self.mask_projection = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)
            if use_mask
            else None
        )
        self.norm1 = nn.GroupNorm(_group_count(out_channels), out_channels)
        self.norm2 = nn.GroupNorm(_group_count(out_channels), out_channels)
        self.activation = nn.GELU()
        self.refine = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, padding=1
        )

    def forward(self, x: Tensor, validity_mask: Optional[Tensor] = None) -> Tensor:
        x = self.value_projection(x)
        if self.use_mask:
            if validity_mask is None:
                raise ValueError("a validity mask is required by this encoder stem.")
            x = x + self.mask_projection(validity_mask)
        x = self.activation(self.norm1(x))
        x = self.activation(self.norm2(self.refine(x)))
        return x


class MultiScaleEncoder(nn.Module):
    """Five-level encoder matching the OADAF-IFNet v2 specification."""

    def __init__(
        self,
        in_channels: int,
        widths: Sequence[int],
        depths: Sequence[int],
        heads: Sequence[int],
        windows: Sequence[int],
        image_size: Tuple[int, int],
        use_mask: bool,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        drop_path: float = 0.0,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if len(widths) != 5 or len(depths) != 5:
            raise ValueError("the encoder requires exactly five widths and depths.")
        self.gradient_checkpointing = gradient_checkpointing
        self.stem = MaskAwareStem(in_channels, widths[0], use_mask=use_mask)
        self.downsamples = nn.ModuleList()
        self.stages = nn.ModuleList()

        total_blocks = max(sum(depths[1:]), 1)
        block_index = 0
        for level in range(1, 5):
            self.downsamples.append(
                nn.Conv2d(
                    widths[level - 1],
                    widths[level],
                    kernel_size=3,
                    stride=2,
                    padding=1,
                )
            )
            level_blocks = []
            resolution = (
                image_size[0] // (2**level),
                image_size[1] // (2**level),
            )
            for local_index in range(depths[level]):
                probability = drop_path * block_index / max(total_blocks - 1, 1)
                if level <= 2:
                    block = ConvNeXtBlock(
                        widths[level],
                        mlp_ratio=mlp_ratio,
                        drop_path=probability,
                    )
                else:
                    use_shift = (
                        local_index % 2 == 1
                        and windows[level] < min(resolution)
                    )
                    block = WindowTransformerBlock(
                        channels=widths[level],
                        heads=heads[level],
                        window_size=windows[level],
                        input_resolution=resolution,
                        shift_size=windows[level] // 2 if use_shift else 0,
                        mlp_ratio=mlp_ratio,
                        dropout=dropout,
                        attention_dropout=attention_dropout,
                        drop_path=probability,
                    )
                level_blocks.append(block)
                block_index += 1
            self.stages.append(nn.ModuleList(level_blocks))

    def _run_block(self, block: nn.Module, x: Tensor) -> Tensor:
        if self.gradient_checkpointing and self.training:
            return checkpoint(block, x, use_reentrant=False)
        return block(x)

    def forward(
        self, x: Tensor, validity_mask: Optional[Tensor] = None
    ) -> Tuple[Tensor, ...]:
        features = [self.stem(x, validity_mask)]
        for downsample, stage in zip(self.downsamples, self.stages):
            x = downsample(features[-1])
            for block in stage:
                x = self._run_block(block, x)
            features.append(x)
        return tuple(features)


class DecoderStage(nn.Module):
    """Bilinear upsample, skip fusion, and ConvNeXt refinement."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        depth: int = 2,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.reduce = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.fuse = nn.Conv2d(
            out_channels + skip_channels, out_channels, kernel_size=1
        )
        self.blocks = nn.Sequential(
            *[
                ConvNeXtBlock(
                    out_channels, mlp_ratio=mlp_ratio, drop_path=drop_path
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = F.interpolate(
            x, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        x = self.reduce(x)
        x = self.fuse(torch.cat((x, skip), dim=1))
        return self.blocks(x)
