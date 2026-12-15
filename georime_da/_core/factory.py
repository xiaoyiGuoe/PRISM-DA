# Inference-only extract. Origin: GeoRIME-DA v6 models/factory.py
"""Construct OADAF-IFNet from a resolved experiment configuration."""

from __future__ import annotations

from typing import Dict

from .oadaf_ifnet_v24 import OADAFIFNetV2, OADAFIFNetV2Config


def build_oadaf_model(config: Dict[str, object]) -> OADAFIFNetV2:
    model_values = dict(config["model"])
    profile = model_values.pop("profile", "base")
    satellite_detail_channels = int(
        model_values.pop("satellite_feature_channels", 64)
    )
    satellite_coarse_channels = int(
        model_values.pop("satellite_coarse_channels", 32)
    )
    model_values.pop("satellite_pixel_hidden_channels", None)
    model_values.pop("satellite_pool_queries", None)
    model_values.pop("satellite_spatial_depth", None)
    model_values.pop("satellite_temporal_heads", None)
    model_values.pop("satellite_cell_chunk_size", None)
    model_values["satellite_channels"] = satellite_coarse_channels
    model_values["satellite_detail_channels"] = satellite_detail_channels
    allowed = {
        "gradient_checkpointing",
        "drop_path",
        "dropout",
        "attention_dropout",
        "expert_initial_gate",
        "expert_scale_init",
        "expert_scale_max",
        "router_decoder_depth",
        "satellite_channels",
        "satellite_detail_channels",
        "satellite_detail_scale_max",
    }
    unknown = set(model_values) - allowed
    if unknown:
        raise ValueError("unsupported model overrides: {}".format(sorted(unknown)))
    if profile == "base":
        architecture = OADAFIFNetV2Config.base(**model_values)
    elif profile == "compact":
        architecture = OADAFIFNetV2Config.compact(**model_values)
    else:
        raise ValueError("model.profile must be base or compact.")
    return OADAFIFNetV2(architecture)
