"""Evaluate a checkpoint on the validation split, with and without GSD degradation.

Reporting both numbers is the honest way to show the cost of going from 1.5 m to 10 m imagery.

    python -m dvd.evaluate --config configs/default.yaml --checkpoint runs/unet_r34_s2sim/best.pt
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import cli_config
from .data.airbus import AirbusShips, build_index, split_index
from .models.unet import load_checkpoint
from .train import validate


def main() -> None:
    cfg, args = cli_config("evaluate")
    ckpt = args.checkpoint or str(Path(cfg["train"]["out_dir"]) / "best.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_checkpoint(cfg, ckpt, device)

    d = cfg["data"]
    idx = build_index(d["airbus_dir"])
    _, va = split_index(idx, d["empty_image_fraction"], d["val_fraction"], d["seed"])
    results = {}
    for name, enabled in [("native_1.5m", False), (f"simulated_{cfg['gsd']['target_m']}m", True)]:
        g = copy.deepcopy(cfg["gsd"])
        g["enabled"] = enabled
        ds = AirbusShips(va, Path(d["airbus_dir"]) / "train_v2", cfg["model"]["input_size"], g)
        dl = DataLoader(ds, batch_size=cfg["train"]["batch_size"], num_workers=cfg["train"]["num_workers"])
        results[name] = validate(model, dl, device)
        print(name, results[name])
    out = Path(cfg["train"]["out_dir"]) / "eval.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
