# Inference-only extract. Origin: regional ADAF-C2, derived from Microsoft ADAF
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from timm.models.layers import DropPath, to_2tuple, trunc_normal_


class Mlp(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):
    """
    Args:
        x: (B, H, W, C)
        window_size (int): window size

    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    # ic(x.shape)
    x = x.view(
        B, H // window_size, window_size,
        W // window_size, window_size, C)
    windows = (
        x.permute(0, 1, 3, 2, 4, 5).contiguous().view(
            -1, window_size, window_size, C)
    )
    return windows


def window_reverse(windows, window_size, H, W):
    """
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image

    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(
        B, H // window_size,
        W // window_size, window_size,
        window_size, -1
    )
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    r"""Window based multi-head self attention (W-MSA) module
    with relative position bias.
    It supports both of shifted and non-shifted window.

    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]):
            The height and width of the window.
        num_heads (int):
            Number of attention heads.
        qkv_bias (bool, optional):
            If True, add a learnable bias to query, key, value.
            Default: True
        qk_scale (float | None, optional):
            Override default qk scale of head_dim ** -0.5 if set
        attn_drop (float, optional):
            Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional):
            Dropout ratio of output. Default: 0.0
    """

    def __init__(
        self,
        dim,
        window_size,
        num_heads,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
    ):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(
                (2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )  # 2*Wh-1 * 2*Ww-1, nH

        # get pair-wise relative position index
        # for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = (
            coords_flatten[:, :, None] - coords_flatten[:, None, :]
        )  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(
            1, 2, 0
        ).contiguous()  # Wh*Ww, Wh*Ww, 2
        # shift to start from 0
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer(
            "relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)

        self.proj_drop = nn.Dropout(proj_drop)

        trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        """
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of
                (num_windows, Wh*Ww, Wh*Ww) or None
        """
        B_, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B_, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = (
            qkv[0],
            qkv[1],
            qkv[2],
        )  # make torchscript happy (cannot use tensor as tuple)

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1],
            -1,
        )  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(
            2, 0, 1
        ).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(
                B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(
                1
            ).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, \
            window_size={self.window_size}, \
                num_heads={self.num_heads}"

    def flops(self, N):
        # calculate flops for 1 window with token length of N
        flops = 0
        # qkv = self.qkv(x)
        flops += N * self.dim * 3 * self.dim
        # attn = (q @ k.transpose(-2, -1))
        flops += self.num_heads * N * (self.dim // self.num_heads) * N
        #  x = (attn @ v)
        flops += self.num_heads * N * N * (self.dim // self.num_heads)
        # x = self.proj(x)
        flops += N * self.dim * self.dim
        return flops


class SwinTransformerBlock(nn.Module):
    r"""Swin Transformer Block.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]):
            Input resulotion.
        num_heads (int):
            Number of attention heads.
        window_size (int):
            Window size.
        shift_size (int):
            Shift size for SW-MSA.
        mlp_ratio (float):
            Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional):
            If True, add a learnable bias to query, key, value.
            Default: True
        qk_scale (float | None, optional):
            Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional):
            Dropout rate.
            Default: 0.0
        attn_drop (float, optional):
            Attention dropout rate.
            Default: 0.0
        drop_path (float, optional):
            Stochastic depth rate.
            Default: 0.0
        act_layer (nn.Module, optional):
            Activation layer.
            Default: nn.GELU
        norm_layer (nn.Module, optional):
            Normalization layer.
            Default: nn.LayerNorm
    """

    def __init__(
        self,
        dim,
        input_resolution,
        num_heads,
        window_size=7,
        shift_size=0,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        if min(self.input_resolution) <= self.window_size:
            # if window size is larger than input resolution,
            # we don't partition windows
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert (
            0 <= self.shift_size < self.window_size
        ), "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim,
            window_size=to_2tuple(self.window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.drop_path = DropPath(
            drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

        if self.shift_size > 0:
            attn_mask = self.calculate_mask(self.input_resolution)
        else:
            attn_mask = None

        self.register_buffer("attn_mask", attn_mask)

    def calculate_mask(self, x_size):
        # calculate attention mask for SW-MSA
        H, W = x_size
        img_mask = torch.zeros((1, H, W, 1))  # 1 H W 1
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(
            img_mask, self.window_size
        )  # nW, window_size, window_size, 1
        mask_windows = mask_windows.view(
            -1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(
            attn_mask != 0, float(-100.0)).masked_fill(
                attn_mask == 0, float(0.0)
        )

        return attn_mask

    def forward(self, x, x_size):
        H, W = x_size
        B, L, C = x.shape
        # assert L == H * W, "input feature has wrong size"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(
                x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2)
            )
        else:
            shifted_x = x

        # partition windows
        x_windows = window_partition(
            shifted_x, self.window_size
        )  # nW*B, window_size, window_size, C
        x_windows = x_windows.view(
            -1, self.window_size * self.window_size, C
        )  # nW*B, window_size*window_size, C

        # W-MSA/SW-MSA (to be compatible for testing
        # on images whose shapes are the multiple of window size
        if self.input_resolution == x_size:
            attn_windows = self.attn(
                x_windows, mask=self.attn_mask
            )  # nW*B, window_size*window_size, C
        else:
            attn_windows = self.attn(
                x_windows, mask=self.calculate_mask(x_size).to(x.device)
            )

        # merge windows
        attn_windows = attn_windows.view(
            -1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(
            attn_windows, self.window_size, H, W)  # B H' W' C

        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(
                shifted_x,
                shifts=(self.shift_size, self.shift_size),
                dims=(1, 2)
            )
        else:
            x = shifted_x
        x = x.view(B, H * W, C)

        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, \
                input_resolution={self.input_resolution}, \
                    num_heads={self.num_heads}, "
            f"window_size={self.window_size}, \
                shift_size={self.shift_size}, \
                    mlp_ratio={self.mlp_ratio}"
        )

    def flops(self):
        flops = 0
        H, W = self.input_resolution
        # norm1
        flops += self.dim * H * W
        # W-MSA/SW-MSA
        nW = H * W / self.window_size / self.window_size
        flops += nW * self.attn.flops(self.window_size * self.window_size)
        # mlp
        flops += 2 * H * W * self.dim * self.dim * self.mlp_ratio
        # norm2
        flops += self.dim * H * W
        return flops


class PatchMerging(nn.Module):
    r"""Patch Merging Layer.

    Args:
        input_resolution (tuple[int]):
            Resolution of input feature.
        dim (int):
            Number of input channels.
        norm_layer (nn.Module, optional):
            Normalization layer.
            Default: nn.LayerNorm
    """

    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        """
        x: B, H*W, C
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."

        x = x.view(B, H, W, C)

        x0 = x[:, 0::2, 0::2, :]  # B H/2 W/2 C
        x1 = x[:, 1::2, 0::2, :]  # B H/2 W/2 C
        x2 = x[:, 0::2, 1::2, :]  # B H/2 W/2 C
        x3 = x[:, 1::2, 1::2, :]  # B H/2 W/2 C
        x = torch.cat([x0, x1, x2, x3], -1)  # B H/2 W/2 4*C
        x = x.view(B, -1, 4 * C)  # B H/2*W/2 4*C

        x = self.norm(x)
        x = self.reduction(x)

        return x

    def extra_repr(self) -> str:
        return f"input_resolution={self.input_resolution}, dim={self.dim}"

    def flops(self):
        H, W = self.input_resolution
        flops = H * W * self.dim
        flops += (H // 2) * (W // 2) * 4 * self.dim * 2 * self.dim
        return flops


class BasicLayer(nn.Module):
    """A basic Swin Transformer layer for one stage.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        num_heads (int):
            Number of attention heads.
        window_size (int):
            Local window size.
        mlp_ratio (float):
            Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional):
            If True, add a learnable bias to query, key, value.
            Default: True
        qk_scale (float | None, optional):
            Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional):
            Dropout rate. Default: 0.0
        attn_drop (float, optional):
            Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional):
            Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional):
            Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional):
            Downsample layer at the end of the layer.
            Default: None
        use_checkpoint (bool):
            Whether to use checkpointing to save memory.
            Default: False.
    """

    def __init__(
        self,
        dim,
        input_resolution,
        depth,
        num_heads,
        window_size,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        downsample=None,
        use_checkpoint=False,
    ):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        # build blocks
        self.blocks = nn.ModuleList(
            [
                SwinTransformerBlock(
                    dim=dim,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=(
                        drop_path[i] if isinstance(
                            drop_path, list) else drop_path
                    ),
                    norm_layer=norm_layer,
                )
                for i in range(depth)
            ]
        )

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(
                input_resolution, dim=dim, norm_layer=norm_layer
            )
        else:
            self.downsample = None

    def forward(self, x, x_size):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, x_size)
            else:
                x = blk(x, x_size)
        if self.downsample is not None:
            x = self.downsample(x)
        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, \
            input_resolution={self.input_resolution}, \
                depth={self.depth}"

    def flops(self):
        flops = 0
        for blk in self.blocks:
            flops += blk.flops()
        if self.downsample is not None:
            flops += self.downsample.flops()
        return flops


class RSTB(nn.Module):
    """Residual Swin Transformer Block (RSTB).

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int):
            Number of blocks.
        num_heads (int):
            Number of attention heads.
        window_size (int):
            Local window size.
        mlp_ratio (float):
            Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional):
            If True, add a learnable bias to query, key, value.
            Default: True
        qk_scale (float | None, optional):
            Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional):
            Dropout rate.
            Default: 0.0
        attn_drop (float, optional):
            Attention dropout rate.
            Default: 0.0
        drop_path (float | tuple[float], optional):
            Stochastic depth rate.
            Default: 0.0
        norm_layer (nn.Module, optional):
            Normalization layer.
            Default: nn.LayerNorm
        downsample (nn.Module | None, optional):
            Downsample layer at the end of the layer.
            Default: None
        use_checkpoint (bool):
            Whether to use checkpointing to save memory.
            Default: False.
        img_size:
            Input image size.
        patch_size:
            Patch size.
        resi_connection:
            The convolutional block before residual connection.
    """

    def __init__(
        self,
        dim,
        input_resolution,
        depth,
        num_heads,
        window_size,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        downsample=None,
        use_checkpoint=False,
        img_size=224,
        patch_size=4,
        resi_connection="1conv",
    ):
        super(RSTB, self).__init__()

        self.dim = dim
        self.input_resolution = input_resolution

        self.residual_group = BasicLayer(
            dim=dim,
            input_resolution=input_resolution,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop=drop,
            attn_drop=attn_drop,
            drop_path=drop_path,
            norm_layer=norm_layer,
            downsample=downsample,
            use_checkpoint=use_checkpoint,
        )

        if resi_connection == "1conv":
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == "3conv":
            # to save parameters and memory
            self.conv = nn.Sequential(
                nn.Conv2d(dim, dim // 4, 3, 1, 1),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim // 4, 1, 1, 0),
                nn.LeakyReLU(negative_slope=0.2, inplace=True),
                nn.Conv2d(dim // 4, dim, 3, 1, 1),
            )

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=0,
            embed_dim=dim,
            norm_layer=None,
        )

        self.patch_unembed = PatchUnEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=0,
            embed_dim=dim,
            norm_layer=None,
        )

    def forward(self, x, x_size):
        return (
            self.patch_embed(
                self.conv(self.patch_unembed(
                    self.residual_group(x, x_size),
                    x_size))
            )
            + x
        )

    def flops(self):
        flops = 0
        flops += self.residual_group.flops()
        H, W = self.input_resolution
        flops += H * W * self.dim * self.dim * 9
        flops += self.patch_embed.flops()
        flops += self.patch_unembed.flops()

        return flops


class PatchEmbed(nn.Module):
    r"""Image to Patch Embedding

    Args:
        img_size (int):
            Image size.
            Default: 224.
        patch_size (int):
            Patch token size.
            Default: 4.
        in_chans (int):
            Number of input image channels.
            Default: 3.
        embed_dim (int):
            Number of linear projection output channels.
            Default: 96.
        norm_layer (nn.Module, optional):
            Normalization layer. Default: None
    """

    def __init__(
        self, img_size=224, patch_size=4,
        in_chans=3, embed_dim=96, norm_layer=None
    ):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [
            img_size[0] // patch_size[0],
            img_size[1] // patch_size[1],
        ]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)  # B Ph*Pw C
        if self.norm is not None:
            x = self.norm(x)
        return x

    def flops(self):
        flops = 0
        H, W = self.img_size
        if self.norm is not None:
            flops += H * W * self.embed_dim
        return flops


class PatchUnEmbed(nn.Module):
    r"""Image to Patch Unembedding

    Args:
        img_size (int):
            Image size.
            Default: 224.
        patch_size (int):
            Patch token size.
            Default: 4.
        in_chans (int):
            Number of input image channels.
            Default: 3.
        embed_dim (int):
            Number of linear projection output channels.
            Default: 96.
        norm_layer (nn.Module, optional):
            Normalization layer.
            Default: None
    """

    def __init__(
        self, img_size=224,
        patch_size=4, in_chans=3,
        embed_dim=96, norm_layer=None
    ):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [
            img_size[0] // patch_size[0],
            img_size[1] // patch_size[1],
        ]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        B, HW, C = x.shape
        # B Ph*Pw C
        x = x.transpose(1, 2).view(
            B, self.embed_dim, x_size[0], x_size[1])
        return x

    def flops(self):
        flops = 0
        return flops


class Upsample(nn.Sequential):
    """Upsample module.

    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.
    """

    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:  # scale = 2^n
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(
                f"scale {scale} is not supported. " +
                "Supported scales: 2^n and 3."
            )
        super(Upsample, self).__init__(*m)


class UpsampleOneStep(nn.Sequential):
    """UpsampleOneStep module
        (the difference with Upsample is that it
            always only has 1conv + 1pixelshuffle)
       Used in lightweight SR to save parameters.

    Args:
        scale (int):
            Scale factor. Supported scales: 2^n and 3.
        num_feat (int):
            Channel number of intermediate features.

    """

    def __init__(
        self, scale, num_feat, num_out_ch, input_resolution=None
    ):
        self.num_feat = num_feat
        self.input_resolution = input_resolution
        m = []
        m.append(nn.Conv2d(
            num_feat, (scale**2) * num_out_ch, 3, 1, 1))
        m.append(nn.PixelShuffle(scale))
        super(UpsampleOneStep, self).__init__(*m)

    def flops(self):
        H, W = self.input_resolution
        flops = H * W * self.num_feat * 3 * 9
        return flops


class PixelShuffleReconstruction(nn.Module):
    """Same-grid reconstruction head with an active PixelShuffle path.

    ADAF predicts analysis fields on the same 160x160 grid as the inputs, so a
    normal super-resolution PixelShuffle head cannot be used directly without
    changing the target size.  This head performs sub-pixel feature refinement
    internally: features are expanded and pixel-shuffled to a finer grid,
    refined there, pixel-unshuffled back to the original grid, then projected to
    the requested output channels.  The final tensor shape remains compatible
    with the existing training data and loss code.
    """

    def __init__(
        self,
        num_feat,
        num_out_ch,
        output_scale=1,
        internal_scale=2,
        input_resolution=None,
    ):
        super().__init__()
        if output_scale < 1 or internal_scale < 1:
            raise ValueError("PixelShuffle scales must be positive integers.")
        self.num_feat = num_feat
        self.num_out_ch = num_out_ch
        self.output_scale = int(output_scale)
        self.internal_scale = int(internal_scale)
        self.input_resolution = input_resolution

        expanded_channels = num_feat * self.internal_scale * self.internal_scale
        output_channels = num_out_ch * self.output_scale * self.output_scale

        self.expand = nn.Conv2d(num_feat, expanded_channels, 3, 1, 1)
        self.pixel_shuffle = nn.PixelShuffle(self.internal_scale)
        self.refine = nn.Sequential(
            nn.Conv2d(num_feat, num_feat, 3, 1, 1),
            nn.LeakyReLU(inplace=True),
        )
        self.pixel_unshuffle = nn.PixelUnshuffle(self.internal_scale)
        self.project = nn.Conv2d(expanded_channels, output_channels, 3, 1, 1)
        self.output_shuffle = (
            nn.PixelShuffle(self.output_scale)
            if self.output_scale > 1
            else nn.Identity()
        )

    def forward(self, x):
        x = self.expand(x)
        x = self.pixel_shuffle(x)
        x = self.refine(x)
        x = self.pixel_unshuffle(x)
        x = self.project(x)
        x = self.output_shuffle(x)
        return x

    def flops(self):
        if self.input_resolution is None:
            return 0
        H, W = self.input_resolution
        s = self.internal_scale
        out_s = self.output_scale
        expanded_channels = self.num_feat * s * s
        output_channels = self.num_out_ch * out_s * out_s
        flops = H * W * self.num_feat * expanded_channels * 9
        flops += (H * s) * (W * s) * self.num_feat * self.num_feat * 9
        flops += H * W * expanded_channels * output_channels * 9
        return flops


class SatelliteTemporalEncoder(nn.Module):
    """Encode the four FY-4B/AGRI observation times without changing input IO."""

    def __init__(
        self,
        time_steps,
        channels_per_time,
        feat_dim,
        hidden_dim=None,
        use_temporal_attention=True,
    ):
        super().__init__()
        hidden_dim = hidden_dim or feat_dim
        self.time_steps = int(time_steps)
        self.channels_per_time = int(channels_per_time)
        self.feat_dim = int(feat_dim)
        self.use_temporal_attention = bool(use_temporal_attention)

        self.conv1 = nn.Conv3d(
            self.channels_per_time,
            hidden_dim,
            kernel_size=(3, 3, 3),
            padding=(1, 1, 1),
        )
        self.act1 = nn.SiLU(inplace=True)
        self.time_embedding = nn.Parameter(
            torch.zeros(1, hidden_dim, self.time_steps, 1, 1)
        )
        self.conv2 = nn.Conv3d(
            hidden_dim,
            self.feat_dim,
            kernel_size=(3, 3, 3),
            padding=(1, 1, 1),
        )
        self.act2 = nn.SiLU(inplace=True)
        if self.use_temporal_attention:
            score_hidden = max(1, self.feat_dim // 2)
            self.temporal_score = nn.Sequential(
                nn.Conv3d(self.feat_dim, score_hidden, kernel_size=1),
                nn.SiLU(inplace=True),
                nn.Conv3d(score_hidden, 1, kernel_size=1),
            )
        else:
            self.temporal_score = None

    def forward(self, x):
        # Input: B, time, channel, H, W. Conv3d expects B, channel, time, H, W.
        if x.ndim != 5:
            raise ValueError(
                "SatelliteTemporalEncoder expects [B, T, C, H, W], "
                f"got {tuple(x.shape)}"
            )
        if x.shape[1] != self.time_steps:
            raise ValueError(
                f"SatelliteTemporalEncoder expected {self.time_steps} "
                f"time steps, got {x.shape[1]}"
            )
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        feat = self.act1(self.conv1(x))
        feat = feat + self.time_embedding
        feat = self.act2(self.conv2(feat))
        if self.temporal_score is None:
            return feat.mean(dim=2)
        weights = torch.softmax(self.temporal_score(feat), dim=2)
        return torch.sum(feat * weights, dim=2)


class StructuredInputStem(nn.Module):
    """Build C2 background, satellite, topography, and innovation features."""

    def __init__(
        self,
        background_channels,
        satellite_time_steps,
        satellite_channels_per_time,
        topography_channels,
        embed_dim,
        satellite_feat_dim=32,
        satellite_hidden_dim=None,
        use_temporal_attention=True,
    ):
        super().__init__()
        self.background_channels = int(background_channels)
        self.satellite_time_steps = int(satellite_time_steps)
        self.satellite_channels_per_time = int(satellite_channels_per_time)
        self.topography_channels = int(topography_channels)
        self.satellite_channels = (
            self.satellite_time_steps * self.satellite_channels_per_time
        )
        self.expected_channels = (
            self.background_channels
            + self.satellite_channels
            + self.topography_channels
        )

        topo_feat_dim = max(1, embed_dim // 4)
        self.background_encoder = nn.Sequential(
            nn.Conv2d(self.background_channels, embed_dim, 3, 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, 3, 1, 1),
            nn.SiLU(inplace=True),
        )
        self.satellite_encoder = SatelliteTemporalEncoder(
            time_steps=self.satellite_time_steps,
            channels_per_time=self.satellite_channels_per_time,
            feat_dim=satellite_feat_dim,
            hidden_dim=satellite_hidden_dim,
            use_temporal_attention=use_temporal_attention,
        )
        self.satellite_project = nn.Sequential(
            nn.Conv2d(satellite_feat_dim, embed_dim, 3, 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, 3, 1, 1),
            nn.SiLU(inplace=True),
        )
        self.topography_encoder = nn.Sequential(
            nn.Conv2d(self.topography_channels, topo_feat_dim, 3, 1, 1),
            nn.SiLU(inplace=True),
        )
        self.obs_equivalent = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, 3, 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, 3, 1, 1),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(embed_dim * 4 + topo_feat_dim, embed_dim, 1, 1, 0),
            nn.SiLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, 3, 1, 1),
        )

    def forward(self, x):
        if x.shape[1] != self.expected_channels:
            raise ValueError(
                f"StructuredInputStem expected {self.expected_channels} "
                f"channels, got {x.shape[1]}"
            )
        bg_end = self.background_channels
        sat_end = bg_end + self.satellite_channels

        background = x[:, :bg_end]
        satellite = x[:, bg_end:sat_end]
        topography = x[:, sat_end:]

        B, _, H, W = satellite.shape
        # Dataset flattening is variable-major: [channel, time, H, W].
        # Restore it, then expose the temporal layout as [B, time, channel, H, W].
        satellite = satellite.contiguous().view(
            B,
            self.satellite_channels_per_time,
            self.satellite_time_steps,
            H,
            W,
        ).permute(0, 2, 1, 3, 4).contiguous()

        background_feat = self.background_encoder(background)
        satellite_feat = self.satellite_project(
            self.satellite_encoder(satellite)
        )
        topography_feat = self.topography_encoder(topography)
        background_obs_equiv = self.obs_equivalent(background_feat)
        innovation_signed = satellite_feat - background_obs_equiv
        innovation_abs = torch.abs(innovation_signed)
        fused = self.fusion(
            torch.cat(
                [
                    background_feat,
                    satellite_feat,
                    topography_feat,
                    innovation_signed,
                    innovation_abs,
                ],
                dim=1,
            )
        )
        return (
            fused + background_feat,
            background_feat,
            satellite_feat,
            innovation_signed,
            innovation_abs,
        )


class VariableVerticalHead(nn.Module):
    """Predict 24 ADAF variables with per-variable vertical mixing."""

    def __init__(
        self,
        in_channels,
        upper_variables=5,
        upper_levels=4,
        surface_channels=4,
    ):
        super().__init__()
        self.upper_variables = int(upper_variables)
        self.upper_levels = int(upper_levels)
        self.surface_channels = int(surface_channels)
        self.upper_channels = self.upper_variables * self.upper_levels

        self.upper_project = nn.Conv2d(
            in_channels, self.upper_channels, 3, 1, 1
        )
        self.vertical_mix = nn.Conv3d(
            self.upper_variables,
            self.upper_variables,
            kernel_size=(3, 1, 1),
            padding=(1, 0, 0),
            groups=self.upper_variables,
        )
        self.surface_project = nn.Conv2d(
            in_channels, self.surface_channels, 3, 1, 1
        )

    @property
    def out_channels(self):
        return self.upper_channels + self.surface_channels

    def forward(self, x):
        upper = self.upper_project(x)
        B, _, H, W = upper.shape
        upper = upper.view(
            B, self.upper_variables, self.upper_levels, H, W
        )
        upper = self.vertical_mix(upper)
        upper = upper.reshape(B, self.upper_channels, H, W)
        surface = self.surface_project(x)
        return torch.cat([upper, surface], dim=1)


class ObservationIncrementBranch(nn.Module):
    """Predict the satellite-driven increment from body and innovation features."""

    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1, 1, 0),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, 1, 1),
            nn.SiLU(inplace=True),
        )
        self.head = VariableVerticalHead(hidden_channels)
        if self.head.out_channels != out_channels:
            raise ValueError(
                f"VariableVerticalHead produces {self.head.out_channels} "
                f"channels, expected {out_channels}"
            )

    def forward(self, x):
        return self.head(self.net(x))


class InnovationAwareObsGate(nn.Module):
    """Gate only the observation-driven increment."""

    def __init__(
        self,
        in_channels,
        out_channels,
        gate_max=1.0,
        gate_init_bias=0.0,
    ):
        super().__init__()
        self.gate_max = float(gate_max)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, 64, 3, 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, out_channels, 1, 1, 0),
        )
        nn.init.constant_(self.net[-1].bias, float(gate_init_bias))

    def forward(self, x, output_size):
        gate = torch.sigmoid(self.net(x)) * self.gate_max
        if gate.shape[-2:] != output_size:
            gate = F.interpolate(
                gate,
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )
        return gate


class EncDec(nn.Module):
    r"""EncDec

    Args:
        img_size (int | tuple(int)):
            Input image size.
            Default 64
        patch_size (int | tuple(int)):
            Patch size.
            Default: 1
        in_chans (int):
            Number of input image channels.
            Default: 3
        embed_dim (int):
            Patch embedding dimension.
            Default: 96
        depths (tuple(int)):
            Depth of each Swin Transformer layer.
        num_heads (tuple(int)):
            Number of attention heads in different layers.
        window_size (int):
            Window size.
            Default: 7
        mlp_ratio (float):
            Ratio of mlp hidden dim to embedding dim.
            Default: 4
        qkv_bias (bool):
            If True, add a learnable bias to query, key, value.
            Default: True
        qk_scale (float):
            Override default qk scale of head_dim ** -0.5 if set.
            Default: None
        drop_rate (float):
            Dropout rate. Default: 0
        attn_drop_rate (float):
            Attention dropout rate. Default: 0
        drop_path_rate (float):
            Stochastic depth rate. Default: 0.1
        norm_layer (nn.Module):
            Normalization layer.
            Default: nn.LayerNorm.
        ape (bool):
            If True,
            add absolute position embedding to the patch embedding.
            Default: False
        patch_norm (bool):
            If True, add normalization after patch embedding.
            Default: True
        use_checkpoint (bool):
            Whether to use checkpointing to save memory.
            Default: False
        upscale:
            Upscale factor.
            2/3/4/8 for image SR,
            1 for denoising and compress artifact reduction
        img_range:
            Image range. 1. or 255.
        resi_connection:
            The convolutional block before residual connection.
            '1conv'/'3conv'
    """

    def __init__(
        self,
        params,
        norm_layer=nn.LayerNorm,
        **kwargs,
    ):
        super(EncDec, self).__init__()
        self.img_range = params.img_range
        if params.in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
        else:
            self.mean = torch.zeros(1, 1, 1, 1)
        self.upscale = params.upscale
        self.window_size = params.window_size

        # 1, encoder
        self.use_adaf_c2 = bool(getattr(params, "use_adaf_c2", False))
        if self.use_adaf_c2 and tuple(to_2tuple(params.patch_size)) != (1, 1):
            raise ValueError(
                "ADAF-C2 uses no-downsampling tokenization; set patch_size: 1."
            )
        self.use_satellite_temporal_encoder = bool(
            getattr(params, "use_satellite_temporal_encoder", False)
        )
        self.use_confidence_gate = bool(
            getattr(params, "use_confidence_gate", False)
        )
        self.use_structured_input = (
            self.use_adaf_c2
            or self.use_satellite_temporal_encoder
            or self.use_confidence_gate
        )
        if self.use_structured_input:
            background_channels = len(
                getattr(params, "inp_hrrr_vars", [])
            ) or params.out_chans
            satellite_time_steps = int(
                getattr(params, "satellite_time_steps", params.obs_time_window)
            )
            satellite_channels_per_time = int(
                getattr(
                    params,
                    "satellite_channels_per_time",
                    len(getattr(params, "inp_satelite_vars", [])) or 8,
                )
            )
            topography_channels = len(
                getattr(params, "topography_vars", [])
            ) or max(
                0,
                params.in_chans
                - background_channels
                - satellite_time_steps * satellite_channels_per_time,
            )
            self.input_stem = StructuredInputStem(
                background_channels=background_channels,
                satellite_time_steps=satellite_time_steps,
                satellite_channels_per_time=satellite_channels_per_time,
                topography_channels=topography_channels,
                embed_dim=params.embed_dim,
                satellite_feat_dim=int(getattr(params, "satellite_feat_dim", 32)),
                satellite_hidden_dim=getattr(
                    params, "satellite_hidden_dim", None
                ),
                use_temporal_attention=bool(
                    getattr(params, "use_temporal_attention", True)
                ),
            )
            if self.input_stem.expected_channels != params.in_chans:
                raise ValueError(
                    "Structured ADAF-C input channels do not match in_chans: "
                    f"{self.input_stem.expected_channels} vs {params.in_chans}"
                )
            self.conv_first = None
        else:
            self.input_stem = None
            self.conv_first = nn.Conv2d(
                params.in_chans, params.embed_dim, 3, 1, 1)

        # 2, decoder
        self.num_layers = len(params.depths)
        if self.num_layers != len(params.num_heads):
            raise ValueError(
                "depths and num_heads must have the same length; "
                f"got {len(params.depths)} and {len(params.num_heads)}"
            )
        self.embed_dim = params.embed_dim
        self.ape = params.ape
        self.patch_norm = params.patch_norm
        self.num_features = params.embed_dim
        self.mlp_ratio = params.mlp_ratio

        # split image into non-overlapping patches
        self.patch_embed = PatchEmbed(
            img_size=(params.img_size_x, params.img_size_y),
            patch_size=params.patch_size,
            in_chans=params.embed_dim,
            embed_dim=params.embed_dim,
            norm_layer=norm_layer if self.patch_norm else None,
        )
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        # merge non-overlapping patches into image
        self.patch_unembed = PatchUnEmbed(
            img_size=(params.img_size_x, params.img_size_y),
            patch_size=params.patch_size,
            in_chans=params.embed_dim,
            embed_dim=params.embed_dim,
            norm_layer=norm_layer if self.patch_norm else None,
        )

        # absolute position embedding
        if self.ape:
            self.absolute_pos_embed = nn.Parameter(
                torch.zeros(1, num_patches, params.embed_dim)
            )
            trunc_normal_(self.absolute_pos_embed, std=0.02)

        self.pos_drop = nn.Dropout(p=params.drop_rate)

        # stochastic depth
        dpr = [
            x.item()
            for x in torch.linspace(
                0, params.drop_path_rate, sum(params.depths))
        ]  # stochastic depth decay rule

        # build Residual Swin Transformer blocks (RSTB)
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            dp_1 = sum(params.depths[:i_layer])
            dp_2 = sum(params.depths[: i_layer + 1])
            layer = RSTB(
                dim=params.embed_dim,
                input_resolution=(
                    patches_resolution[0], patches_resolution[1]),
                depth=params.depths[i_layer],
                num_heads=params.num_heads[i_layer],
                window_size=params.window_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=params.qkv_bias,
                qk_scale=params.qk_scale,
                drop=params.drop_rate,
                attn_drop=params.attn_drop_rate,
                drop_path=dpr[dp_1:dp_2],
                norm_layer=norm_layer,
                downsample=None,
                use_checkpoint=params.use_checkpoint,
                img_size=(params.img_size_x, params.img_size_y),
                patch_size=params.patch_size,
                resi_connection=params.resi_connection,
            )
            self.layers.append(layer)
        self.norm = norm_layer(self.num_features)

        # build the last conv layer in deep feature extraction
        if params.resi_connection == "1conv":
            self.conv_after_body = nn.Conv2d(
                params.embed_dim, params.embed_dim, 3, 1, 1
            )
        elif params.resi_connection == "3conv":
            # to save parameters and memory
            self.conv_after_body = nn.Sequential(
                nn.Conv2d(
                    params.embed_dim, params.embed_dim // 4, 3, 1, 1),
                nn.LeakyReLU(
                    negative_slope=0.2, inplace=True),
                nn.Conv2d(
                    params.embed_dim // 4, params.embed_dim // 4, 1, 1, 0),
                nn.LeakyReLU(
                    negative_slope=0.2, inplace=True),
                nn.Conv2d(
                    params.embed_dim // 4, params.embed_dim, 3, 1, 1),
            )

        # 3, reconstruction / increment heads
        if self.use_adaf_c2:
            self.conv_before_upsample = None
            self.reconstruction = None
            self.background_increment_branch = nn.Sequential(
                nn.Conv2d(params.embed_dim, params.embed_dim, 3, 1, 1),
                nn.SiLU(inplace=True),
                VariableVerticalHead(params.embed_dim),
            )
            self.observation_increment_branch = ObservationIncrementBranch(
                in_channels=params.embed_dim * 4,
                hidden_channels=params.embed_dim,
                out_channels=params.out_chans,
            )
            self.obs_gate = InnovationAwareObsGate(
                in_channels=params.embed_dim * 5,
                out_channels=params.out_chans,
                gate_max=float(getattr(params, "gate_max", 1.0)),
                gate_init_bias=float(getattr(params, "gate_init_bias", 0.0)),
            )
            self.confidence_gate = None
        else:
            self.conv_before_upsample = nn.Sequential(
                nn.Conv2d(params.embed_dim, params.num_feat, 3, 1, 1),
                nn.LeakyReLU(inplace=True),
            )
            self.reconstruction = PixelShuffleReconstruction(
                num_feat=params.num_feat,
                num_out_ch=params.out_chans,
                output_scale=params.upscale,
                internal_scale=getattr(
                    params, "reconstruction_pixel_shuffle_scale", 2),
                input_resolution=(params.img_size_x, params.img_size_y),
            )
            self.background_increment_branch = None
            self.observation_increment_branch = None
            self.obs_gate = None
            self.confidence_gate = None
        self.store_confidence_gate = bool(
            getattr(params, "store_confidence_gate", False)
        )
        self.latest_confidence_gate = None
        self.latest_increment_bg = None
        self.latest_increment_obs = None

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"absolute_pos_embed"}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {"relative_position_bias_table"}

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (
            self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (
            self.window_size - w % self.window_size) % self.window_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), "reflect")
        return x

    def forward_features(self, x):
        x_size = (x.shape[2], x.shape[3])
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        for layer in self.layers:
            x = layer(x, x_size)

        x = self.norm(x)  # B L C
        x = self.patch_unembed(x, x_size)

        return x

    def forward(self, x):
        H, W = x.shape[2:]
        x = self.check_image_size(x)

        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range

        if self.use_structured_input:
            (
                x,
                background_feat,
                satellite_feat,
                innovation_signed,
                innovation_abs,
            ) = self.input_stem(x)
        else:
            x = self.conv_first(x)
            background_feat = None
            satellite_feat = None
            innovation_signed = None
            innovation_abs = None

        x = self.conv_after_body(self.forward_features(x)) + x
        if self.use_adaf_c2:
            body_feat = x
            increment_bg = self.background_increment_branch(body_feat)
            obs_input = torch.cat(
                [body_feat, satellite_feat, innovation_signed, innovation_abs],
                dim=1,
            )
            increment_obs = self.observation_increment_branch(obs_input)
            gate_input = torch.cat(
                [
                    body_feat,
                    background_feat,
                    satellite_feat,
                    innovation_signed,
                    innovation_abs,
                ],
                dim=1,
            )
            gate = self.obs_gate(gate_input, output_size=increment_bg.shape[-2:])
            increment = increment_bg + gate * increment_obs
            self.latest_increment_bg = increment_bg.detach()
            self.latest_increment_obs = increment_obs.detach()
            self.latest_confidence_gate = (
                gate.detach() if self.store_confidence_gate else None
            )
        else:
            x = self.conv_before_upsample(x)
            increment = self.reconstruction(x)
            self.latest_confidence_gate = None
            self.latest_increment_bg = None
            self.latest_increment_obs = None
        x = increment

        x = x / self.img_range + self.mean

        return x[:, :, : H * self.upscale, : W * self.upscale]

    def flops(self):
        flops = 0
        H, W = self.patches_resolution
        input_channels = self.embed_dim if self.use_structured_input else 3
        flops += H * W * input_channels * self.embed_dim * 9
        flops += self.patch_embed.flops()
        for i, layer in enumerate(self.layers):
            flops += layer.flops()
        flops += H * W * self.embed_dim * self.embed_dim * 9
        if self.reconstruction is not None:
            flops += self.reconstruction.flops()
        return flops


if __name__ == "__main__":

    params = {
        "upscale": 1,
        "in_chans": 8,
        "out_chans": 4,
        "img_size_x": 960,
        "img_size_y": 480,
        "window_size": 4,
        "patch_size": 5,
        "num_feat": 64,
        "drop_rate": 0.1,
        "drop_path_rate": 0.1,
        "attn_drop_rate": 0.1,
        "ape": False,
        "patch_norm": True,
        "use_checkpoint": False,
        "resi_connection": "1conv",
        "qkv_bias": True,
        "qk_scale": None,
        "img_range": 1.0,
        "depths": [3],  # [3]
        "embed_dim": 64,  # need be divisible by num_heads
        "num_heads": [4],
        "mlp_ratio": 2,
    }
    import argparse

    params = argparse.Namespace(**params)
    model = EncDec(
        params,
    )

    print(model)

    x = torch.randn((1, 8, 960, 480))
    x = model(x)
    print(x.shape)
