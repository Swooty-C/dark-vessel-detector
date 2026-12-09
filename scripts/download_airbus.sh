#!/usr/bin/env bash
# Downloads the Kaggle Airbus Ship Detection Challenge data.
# Prereqs: `pip install kaggle`, ~/.kaggle/kaggle.json, and accepting the
# competition rules at https://www.kaggle.com/c/airbus-ship-detection/rules
set -euo pipefail
OUT=data/airbus
mkdir -p "$OUT"
kaggle competitions download -c airbus-ship-detection -p "$OUT"
cd "$OUT"
unzip -q -o airbus-ship-detection.zip
rm airbus-ship-detection.zip
echo "train images: $(ls train_v2 | wc -l)  (expected 192556)"
