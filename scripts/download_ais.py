"""Download MarineCadastre daily AIS GeoParquet files (U.S. waters, 2024).

Files are named ais-YYYY-MM-DD.parquet (one per day, up to ~325 MB each).
Filename list: https://github.com/ocm-marinecadastre/ais-vessel-traffic/blob/main/data/daily-2024-parquet-filenames.md

    python scripts/download_ais.py --start 2024-03-01 --end 2024-03-07 --out data/ais

Tip: only download the days that match your Sentinel-2 acquisition dates.
`python -m dvd.inference.sentinel2` writes those dates to outputs/s2/scenes.csv.
"""
from __future__ import annotations

import argparse
import datetime as dt
import urllib.request
from pathlib import Path

BASE = "https://ocmgeodatastor1.blob.core.windows.net/marinecadastre/ais{year}/ais-{date}.parquet"


def daterange(start: dt.date, end: dt.date):
    d = start
    while d <= end:
        yield d
        d += dt.timedelta(days=1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--dates", nargs="*", help="explicit list of YYYY-MM-DD (overrides start/end)")
    p.add_argument("--out", default="data/ais")
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.dates:
        days = [dt.date.fromisoformat(d) for d in a.dates]
    else:
        days = list(daterange(dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)))

    for d in days:
        url = BASE.format(year=d.year, date=d.isoformat())
        dest = out / f"ais-{d.isoformat()}.parquet"
        if dest.exists():
            print(f"skip {dest.name}")
            continue
        print(f"get  {url}")
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)


if __name__ == "__main__":
    main()
