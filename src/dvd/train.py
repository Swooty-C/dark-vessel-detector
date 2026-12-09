"""Train the ship segmentation model.

    python -m dvd.train --config configs/default.yaml
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import cli_config
from .data.airbus import AirbusShips, build_index, split_index
from .metrics import object_f2, pixel_iou
from .models.unet import BCEDiceLoss, build_model


def make_loaders(cfg: dict):
    d = cfg["data"]
    idx = build_index(d["airbus_dir"])
    tr, va = split_index(idx, d["empty_image_fraction"], d["val_fraction"], d["seed"])
    img_dir = Path(d["airbus_dir"]) / "train_v2"
    kw = dict(image_dir=img_dir, input_size=cfg["model"]["input_size"], gsd_cfg=cfg["gsd"])
    t = cfg["train"]
    train_dl = DataLoader(AirbusShips(tr, augment=True, **kw), batch_size=t["batch_size"], shuffle=True,
                          num_workers=t["num_workers"], pin_memory=True, drop_last=True, persistent_workers=t["num_workers"] > 0)
    val_dl = DataLoader(AirbusShips(va, augment=False, **kw), batch_size=t["batch_size"], shuffle=False,
                        num_workers=t["num_workers"], pin_memory=True)
    return train_dl, val_dl, len(tr), len(va)


@torch.no_grad()
def validate(model, dl, device, max_batches: int | None = None) -> dict:
    model.eval()
    ious, f2s = [], []
    for b, (x, y) in enumerate(dl):
        if max_batches and b >= max_batches:
            break
        p = (torch.sigmoid(model(x.to(device))) > 0.5).cpu().numpy()[:, 0]
        y = y.numpy()[:, 0]
        for pi, yi in zip(p, y):
            ious.append(pixel_iou(pi, yi))
            f2s.append(object_f2(pi, yi))
    return {"pixel_iou": float(np.mean(ious)), "object_f2": float(np.mean(f2s))}


def main() -> None:
    cfg, _ = cli_config("train ship segmentation")
    t = cfg["train"]
    out = Path(t["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_dl, val_dl, ntr, nva = make_loaders(cfg)
    print(f"train {ntr:,} images | val {nva:,} images | device {device}")

    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=t["lr"], total_steps=t["epochs"] * len(train_dl))
    scaler = torch.amp.GradScaler(enabled=t["amp"] and device == "cuda")
    loss_fn = BCEDiceLoss()

    best, history = -1.0, []
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        t0, running = time.time(), 0.0
        for x, y in tqdm(train_dl, desc=f"epoch {epoch}"):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=t["amp"] and device == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
        metrics = validate(model, val_dl, device)
        metrics.update(epoch=epoch, train_loss=running / len(train_dl), sec=round(time.time() - t0))
        history.append(metrics)
        print(json.dumps(metrics))
        if metrics["object_f2"] > best:
            best = metrics["object_f2"]
            torch.save({"model": model.state_dict(), "cfg": cfg, "metrics": metrics}, out / "best.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2))
    print(f"best object F2: {best:.4f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
