"""Public entry point: one observation window in, one analysis field out."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import torch

from ._core.schema import OBSERVATION_VARIABLES, STATE_VARIABLES, ORBIT_TO_ID

SOURCE_MODEL_SHA256 = "29e8b9413291e434e30446317dc062b10991e4b475ecaa58802ef9525d4f49b1"
TIME_FORMAT = "%Y-%m-%d_%H"
OBS_OFFSETS = (0, 6, 12, 18)
SAT_OFFSETS = (-6, 0, 6, 12)
GRID_SHAPE = (160, 160)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(data)
    return h.hexdigest()


def checked(path: Path, expected: str) -> Path:
    if re.fullmatch("[0-9a-f]{64}", expected) is None or digest(path) != expected:
        raise ValueError(f"File integrity check failed: {path}")
    return path


def parse_time(text: str) -> datetime:
    d = datetime.strptime(text, TIME_FORMAT)
    if d.strftime(TIME_FORMAT) != text or d.hour % 6:
        raise ValueError(f"Expected an analysis time YYYY-MM-DD_HH with HH=00/06/12/18 UTC: {text}")
    return d


def npz_field(path, expected, shape, mask=False):
    with np.load(checked(path, expected), allow_pickle=False) as f:
        if set(f.files) != ({"value", "mask"} if mask else {"value"}):
            raise ValueError(f"Unexpected tensor keys in {path}")
        data = f["value"]
        valid = f["mask"] if mask else None
    if data.dtype != np.float32 or data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f"Invalid float32 input array in {path}")
    if mask and (valid.dtype != np.uint8 or valid.shape != data.shape or (valid > 1).any()):
        raise ValueError(f"Invalid input mask in {path}")
    return data, valid


class DemoMonth:
    """The curated one-month input dataset, not a benchmark or a target set."""

    def __init__(self, path: Path):
        self.root = Path(path)
        self.spec = json.loads((self.root / "index.json").read_text(encoding="utf-8"))
        if self.spec["schema"] != "georime-da.normalized.north.1" or self.spec["month_utc"] != "2025-09":
            raise ValueError("Expected the September 2025 north demo dataset")
        if self.spec["orbit"] != "1050E" or self.spec["source_model_checkpoint_sha256"] != SOURCE_MODEL_SHA256:
            raise ValueError("Demo input does not match the release model")
        if tuple(self.spec["observation_offsets_hours"]) != OBS_OFFSETS or tuple(self.spec["satellite_offsets_hours"]) != SAT_OFFSETS:
            raise ValueError("Changed observation window")
        self.initial_times = tuple(self.spec["initial_times"])
        if tuple(sorted(set(self.initial_times))) != self.initial_times or len(self.initial_times) != 112:
            raise ValueError("Unexpected demo index size or order")
        for t in self.initial_times:
            if any((parse_time(t) + timedelta(hours=h)).strftime("%Y-%m") != self.spec["month_utc"]
                   for h in (*OBS_OFFSETS, *SAT_OFFSETS)):
                raise ValueError(f"Observation window crosses the demo month: {t}")

    def inputs(self, initial_time: str, satellite_pixels: int):
        if initial_time not in self.initial_times:
            raise ValueError(f"{initial_time} is not an eligible demo initial time; use --list-times")
        stamp = parse_time(initial_time)
        sha_by_group = self.spec["files_sha256"]

        def item(group, time, shape, mask=False):
            return npz_field(self.root/group/(time+".npz"), sha_by_group[group][time], shape, mask)

        def window(group, offsets, shape):
            frames = [item(group, (stamp + timedelta(hours=h)).strftime(TIME_FORMAT), shape, True)
                      for h in offsets]
            return tuple(np.stack(part) for part in zip(*frames))

        bg, _ = item("background", initial_time, (24, *GRID_SHAPE))
        obs, obs_mask = window("observations_4d", OBS_OFFSETS, (10, *GRID_SHAPE))
        sat, sat_mask = window("fy4b", SAT_OFFSETS, (8, satellite_pixels))
        topo, _ = npz_field(self.root/"topography.npz", self.spec["topography_sha256"], (1, *GRID_SHAPE))
        return dict(background=bg, observations_4d=obs,
                    observations_4d_mask=obs_mask.astype(np.float32),
                    satellite_highres=sat, satellite_highres_mask=sat_mask,
                    satellite_orbit_id=np.asarray(ORBIT_TO_ID["1050E"],dtype=np.int64),
                    topography_raw=topo)


def load_model(weights_root: Path, device: torch.device):
    """Reconstruct the published architecture, with no legacy/training checkpoints."""
    from ._core.adaf_adapter import ADAFC2Adapter
    from ._core.afnonet import AFNONet
    from ._core.factory import build_oadaf_model
    from ._core.fd_adapter import FDVarFormerAdapter
    from ._core.fdvarformer import FDVarFormer, Model_H, Solver
    from ._core.highres_satellite_encoder import HighResolutionSatelliteEncoder
    from ._core.schema import OBSERVATION_STATE_INDICES, SATELLITE_ORBITS
    from ._core.system import JointOADAFSystem

    root = Path(weights_root)
    spec = json.loads((root/"architecture.json").read_text(encoding="utf-8"))
    if spec["schema"] != "georime-da.north.v6.inference.1" or spec["source_final_checkpoint_sha256"] != SOURCE_MODEL_SHA256:
        raise ValueError("Not the authenticated north-v6 inference export")
    weights = torch.load(checked(root/"georime_da_north_v6_weights.pt",spec["weights_sha256"]),
                         map_location="cpu", weights_only=True, mmap=True)
    if len(weights) != spec["tensor_count"] or not all(isinstance(t, torch.Tensor) for t in weights.values()):
        raise ValueError("Expected tensor-only model weights")

    fd = spec["fd"]
    solver = Solver(AFNONet(**fd["phi_r"]), Model_H(**fd["mod_H"]), FDVarFormer(**fd["m_Grad"]),
                    fd["num_vars"], fd["obserr"], fd["shape_data"], fd["n_iter"])
    fdv = FDVarFormerAdapter(solver, weights["fdvarformer.physical_std"], OBSERVATION_STATE_INDICES)
    cfg = spec["model"]
    nfeat = cfg.get("satellite_feature_channels", 64)
    common_mean = weights["adaf.common_mean"]
    common_std = weights["adaf.common_std"]
    adaf = ADAFC2Adapter(spec["adaf"], checked(root/"adaf_stats.csv", spec["adaf_stats_sha256"]),
                         common_mean, common_std, nfeat)
    geometry_paths = {orbit:checked(root/f"geometry_{orbit}.npz", spec["geometry"][orbit]["sha256"])
                      for orbit in SATELLITE_ORBITS}
    coarse_mean = weights["coarse_satellite_mean"].reshape(4, 8)
    coarse_std = weights["coarse_satellite_std"].reshape(4, 8)
    enc = HighResolutionSatelliteEncoder(
        geometry_paths=geometry_paths, output_channels=nfeat,
        pixel_hidden_channels=cfg.get("satellite_pixel_hidden_channels",64),
        pool_queries=cfg.get("satellite_pool_queries",4),
        spatial_depth=cfg.get("satellite_spatial_depth",3),
        temporal_heads=cfg.get("satellite_temporal_heads",4),
        cell_chunk_size=cfg.get("satellite_cell_chunk_size",1024),
        gradient_checkpointing=cfg.get("gradient_checkpointing", True),
        highres_mean=weights["satellite_encoder.highres_mean"].reshape(8),
        highres_std=weights["satellite_encoder.highres_std"].reshape(8),
        coarse_mean=coarse_mean, coarse_std=coarse_std)
    system = JointOADAFSystem(build_oadaf_model({"model":cfg}),fdv,adaf,enc,
                              coarse_satellite_mean=coarse_mean, coarse_satellite_std=coarse_std)
    system.load_state_dict(weights, strict=True)
    return system.requires_grad_(False).eval().to(device), spec


def analysis_normalized(system, inputs, device):
    """Forward only. The solver still needs local differentiation of the state."""
    if torch.is_inference_mode_enabled():
        raise RuntimeError("Use no_grad rather than inference_mode: the internal 4D solver differentiates the state.")
    with torch.no_grad():
        tensors = {k:torch.from_numpy(np.asarray(v)).unsqueeze(0).to(device) for k,v in inputs.items()}
        analysis = system(**tensors).analysis
        if tuple(analysis.shape) != (1,24,*GRID_SHAPE) or not torch.isfinite(analysis).all().item():
            raise ValueError("Inference output has unexpected shape or non-finite values")
        return analysis[0].detach().cpu().numpy()


def write_analysis(path, analysis, initial_time):
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Use a .npz output path")
    if path.exists():
        raise FileExistsError(path)
    if analysis.shape != (24,*GRID_SHAPE) or not np.isfinite(analysis).all():
        raise ValueError("Invalid analysis field")
    path.parent.mkdir(parents=True, exist_ok=True)
    units = {"z":"m2 s-2","r":"%","t":"K","u":"m s-1","v":"m s-1",
             "u10":"m s-1","v10":"m s-1","t2m":"K","msl":"Pa"}
    with tempfile.NamedTemporaryFile(mode="wb+",
                                     dir=path.parent, suffix=".pending", delete=False) as f:
        temp=Path(f.name)
        np.savez_compressed(f, analysis=analysis.astype(np.float32, copy=False),
                            initial_time_utc=np.asarray(initial_time),
                            variables=np.asarray(STATE_VARIABLES),
                            units=np.asarray([units[v.split("@")[0]] for v in STATE_VARIABLES]),
                            latitude=50.0-0.25*np.arange(160,dtype=np.float32),
                            longitude=100.0+0.25*np.arange(160,dtype=np.float32))
    try:
        if path.exists():
            raise FileExistsError(path)
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--demo", type=Path, required=True, help="Directory containing the one-month index.json")
    p.add_argument("--weights", type=Path, help="Directory containing architecture.json and model tensors")
    p.add_argument("--time", help="Eligible UTC initial time, e.g., 2025-09-19_00")
    p.add_argument("--output", type=Path, help="New .npz file for the 24-channel physical analysis")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--list-times", action="store_true")
    a = p.parse_args()
    demo = DemoMonth(a.demo)
    if a.list_times:
        print("\n".join(demo.initial_times))
        return
    if a.weights is None or a.time is None or a.output is None or a.cpu_threads<1:
        p.error("To run inference, pass --weights, --time, --output and positive --cpu-threads")
    if a.output.exists():
        p.error("Output already exists; choose a new name")
    if a.time not in demo.initial_times:
        p.error("Time is not in this demo; use --list-times")
    dev = torch.device("cuda:0" if a.device=="auto" and torch.cuda.is_available()
                      else "cpu" if a.device=="auto" else a.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable; install a suitable PyTorch build or pass --device cpu")
    torch.set_num_threads(a.cpu_threads)
    if dev.type=="cuda":
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    system, spec = load_model(a.weights, dev)
    for orbit, item in spec["geometry"].items():
        if item["sha256"] != demo.spec["geometries_sha256"][orbit]:
            raise ValueError(f"Demo/model geometry mismatch: {orbit}")
    pixel_count = system.satellite_encoder.geometry[str(ORBIT_TO_ID["1050E"])].num_pixels
    normalized=analysis_normalized(system, demo.inputs(a.time, pixel_count), dev)
    mean=system.adaf.common_mean.detach().cpu().numpy().reshape(24,1,1)
    std=system.adaf.common_std.detach().cpu().numpy().reshape(24,1,1)
    write_analysis(a.output, normalized*std+mean, a.time)
    print(f"Saved single-step physical analysis {a.output} | 24 x 160 x 160 | UTC {a.time}")


if __name__ == "__main__":
    main()
