"""How much can imagery be compressed before ship detection breaks?

Satellites are bandwidth-limited on downlink, and imagery providers ship compressed
products. This sweeps JPEG / WebP quality, and for each setting measures:
  bpp        bits per pixel actually stored
  psnr_db    pixel fidelity vs the original
  object_f2  detection quality of the trained model on the decoded image

The useful output is the "knee": the lowest bpp where object F2 is still within ~1 point
of uncompressed. Also reports how much space each label (mask) encoding takes.

    python -m dvd.compression.benchmark --config configs/default.yaml
"""
from __future__ import annotations

import io
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ..data.rle import rle_encode


def encode_decode(img: np.ndarray, fmt: str, quality: int | None) -> tuple[np.ndarray, int]:
    buf = io.BytesIO()
    pil = Image.fromarray(img)
    if fmt == "PNG":
        pil.save(buf, format="PNG", optimize=True)
    else:
        pil.save(buf, format=fmt, quality=quality)
    n = buf.tell()
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB")), n


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def mask_storage(mask: np.ndarray) -> dict[str, int]:
    """Bytes needed to store one binary mask under different encodings."""
    buf = io.BytesIO()
    Image.fromarray(mask * 255).convert("1").save(buf, format="PNG", optimize=True)
    return {
        "raw_uint8": mask.size,
        "bitpacked": np.packbits(mask).nbytes,
        "bitpacked+zlib": len(zlib.compress(np.packbits(mask).tobytes(), 9)),
        "rle_text": len(rle_encode(mask).encode()),
        "png_1bit": buf.tell(),
    }


def settings(cfg: dict) -> list[tuple[str, int | None]]:
    c = cfg["compression"]
    return ([("PNG", None)] + [("JPEG", q) for q in c["jpeg_qualities"]]
            + [("WEBP", q) for q in c["webp_qualities"]])


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    from ..config import cli_config
    from ..data.airbus import AirbusShips, build_index, split_index
    from ..metrics import object_f2, pixel_iou
    from ..models.unet import load_checkpoint

    cfg, args = cli_config("compression vs accuracy")
    c = cfg["compression"]
    out = Path(c["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_checkpoint(cfg, args.checkpoint or str(Path(cfg["train"]["out_dir"]) / "best.pt"), device)

    d = cfg["data"]
    _, va = split_index(build_index(d["airbus_dir"]), d["empty_image_fraction"], d["val_fraction"], d["seed"])
    va = va[va.n_ships > 0].sample(min(c["n_images"], (va.n_ships > 0).sum()), random_state=0)
    ds = AirbusShips(va, Path(d["airbus_dir"]) / "train_v2", cfg["model"]["input_size"], cfg["gsd"])

    rows, mask_rows = [], []
    for i in range(len(ds)):
        img, mask = ds.load_raw(i)
        mask_rows.append(mask_storage(mask))
        for fmt, q in settings(cfg):
            dec, nbytes = encode_decode(img, fmt, q)
            x, y = ds.prepare(dec, mask)
            with torch.no_grad():
                p = (torch.sigmoid(model(ds.to_tensor(x)[None].to(device))) > 0.5).cpu().numpy()[0, 0]
            rows.append(dict(fmt=fmt, quality=q, bpp=8 * nbytes / (img.shape[0] * img.shape[1]),
                             psnr_db=psnr(img, dec), pixel_iou=pixel_iou(p, y), object_f2=object_f2(p, y)))
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(ds)}")

    res = pd.DataFrame(rows).groupby(["fmt", "quality"], dropna=False).mean().reset_index()
    res.to_csv(out / "compression_results.csv", index=False)
    pd.DataFrame(mask_rows).mean().rename("mean_bytes").to_csv(out / "mask_storage.csv")
    print(res.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for fmt, g in res[res.fmt != "PNG"].groupby("fmt"):
        g = g.sort_values("bpp")
        ax.plot(g.bpp, g.object_f2, marker="o", label=fmt)
    ref = res[res.fmt == "PNG"].object_f2.iloc[0]
    ax.axhline(ref, ls="--", c="gray", label="lossless (PNG)")
    ax.set_xscale("log")
    ax.set_xlabel("bits per pixel (log)")
    ax.set_ylabel("object F2")
    ax.set_title("Detection quality vs compression")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "f2_vs_bpp.png", dpi=150)


if __name__ == "__main__":
    main()
