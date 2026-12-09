from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def cli_config(description: str = "") -> tuple[dict[str, Any], argparse.Namespace]:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--checkpoint", default=None, help="model weights (.pt)")
    args = p.parse_args()
    return load_config(args.config), args
