# Inference-only extract. Origin: GeoRIME-DA frozen 4DVarFormer adapter
"""External 4DVarFormer adapter for arbitrary current backgrounds."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Dict, Sequence

import torch
from torch import Tensor, nn


class FDVarFormerAdapter(nn.Module):
    """Preserve the exported solver while exposing batch masks and innovations."""

    def __init__(self, solver, physical_std, observation_indices):
        super().__init__()
        self.model = solver
        self.register_buffer("physical_std", physical_std.detach().float().reshape(-1))
        self.register_buffer("observation_indices", torch.as_tensor(observation_indices, dtype=torch.long))
        self.trainable_scope = "frozen"
        self.requires_grad_(False)


    def _embed_observations(
        self, observations: Tensor, observation_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        batch, slots, _, height, width = observations.shape
        yobs = observations.new_zeros((batch, slots, 24, height, width))
        mask = observation_mask.new_zeros((batch, slots, 24, height, width))
        yobs[:, :, self.observation_indices] = observations
        mask[:, :, self.observation_indices] = observation_mask
        return yobs, mask

    def forward(
        self,
        background: Tensor,
        observations: Tensor,
        observation_mask: Tensor,
        detach_output: bool,
    ) -> Dict[str, Tensor]:
        caller_grad_enabled = torch.is_grad_enabled()
        # Solver.var_cost calls torch.autograd.grad even when all exported
        # parameters are frozen.  enable_grad is therefore mandatory in eval.
        precision_context = (
            torch.autocast(device_type="cuda", enabled=False)
            if background.device.type == "cuda"
            else nullcontext()
        )
        with torch.enable_grad(), precision_context:
            state = background.float()
            if not state.requires_grad:
                state = state.detach().requires_grad_(True)
            yobs, mask = self._embed_observations(
                observations.float(), observation_mask.float()
            )
            analysis = self.model(state, yobs, mask, self.physical_std)
            forecasts = torch.stack(tuple(self.model.preds), dim=1)
            equivalent = forecasts[:, :, self.observation_indices]
            innovation = (observations.float() - equivalent) * observation_mask.float()
            increment = analysis - state
            # Solver keeps forecast tensors on a mutable diagnostics list.
            # Innovation is detached below, so retaining that list would only
            # keep an unnecessary FourCastNet graph alive between batches.
            self.model.preds = []
        if detach_output or not caller_grad_enabled:
            analysis = analysis.detach()
            increment = increment.detach()
        # Innovation was an offline feature in v2.  Stop its gradient through
        # FourCastNet while recomputing its value for every current background.
        innovation = innovation.detach()
        return {
            "analysis": analysis.float(),
            "increment": increment.float(),
            "innovation": innovation.float(),
        }
