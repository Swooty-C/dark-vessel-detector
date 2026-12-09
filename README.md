# Dark Vessel Detector

Finds ships in free optical satellite imagery and flags the ones that **weren't broadcasting AIS** at that moment.
The area of interest is the Houston Ship Channel and Galveston Bay.

```
Kaggle Airbus (1.5 m)  ──train──▶  U-Net ship segmenter (trained at simulated 10 m)
                                            │
Sentinel-2 L2A (10 m) ──STAC──▶ water/cloud mask ──▶ tiled inference ──▶ detections (lon, lat, length)
                                                                                 │
MarineCadastre AIS (GeoParquet) ──DuckDB/Arrow──▶ position at image time ──▶ Hungarian match
                                                                                 │
                                                       dark candidates · undetected AIS · Streamlit map
```

## Results

> Fill these in after you run the pipeline. Don't publish numbers you didn't measure.

| Metric | Value |
|---|---|
| Object F2 @ 1.5 m (native Airbus val) | _TBD_ |
| Object F2 @ simulated 10 m | _TBD_ |
| Sentinel-2 scenes processed | _TBD_ |
| Detections matched to AIS | _TBD_ % |
| Dark candidates (manually reviewed) | _TBD_ |
| Lowest JPEG quality within 1 F2 point of lossless | _TBD_ bpp |

## What each part demonstrates

| Area | Where | What it does |
|---|---|---|
| **ML on optical imagery** | `data/airbus.py`, `models/unet.py`, `train.py` | U-Net (ResNet-34 encoder), BCE + Dice loss for class imbalance. Scored with the Airbus object-level F2 metric (`metrics.py`) |
| **Sensor domain gap** | `data/gsd.py` | Trains at 10 m information content on a fixed 1.5 m pixel grid. Drops labels for ships too small to see at 10 m |
| **Large data** | `data/airbus.py`, `ais/load.py` | 192k-image index cached to Parquet, lazy per-item loading, empty-image subsampling. AIS read with column projection, row-group predicate pushdown and batch streaming, so a 300 MB day never sits fully in memory |
| **OSINT fusion** | `fusion/match.py` | Interpolates or dead-reckons every vessel to the image timestamp. Assigns detections globally with the Hungarian algorithm using distance and length cost, with a gate |
| **Compression** | `compression/benchmark.py`, `storage/cog.py` | Plots accuracy against bits per pixel for JPEG and WebP. Compares mask encodings (RLE, bitpacked, PNG). Stores outputs as uint8 Cloud-Optimized GeoTIFFs with ZSTD |
| **Remote sensing basics** | `inference/sentinel2.py` | Windowed reads of only the area of interest, the L2A BOA offset fix, an NDWI water mask with ship holes filled, and SCL cloud masking |

## Quickstart

```bash
make install
make data-airbus                 # Kaggle API key + accept competition rules first
make train                       # ~15 epochs; use a GPU (Colab / Kaggle notebooks work)
make eval                        # native vs simulated-10 m scores
make infer                       # Sentinel-2 over Galveston Bay -> outputs/s2
make data-ais START=2024-03-01 END=2024-05-31   # or only the dates printed by `make infer`
make fuse
make compress
make app
make test                        # 21 unit tests, synthetic data, no downloads
```

All settings are in `configs/default.yaml`.

## Design decisions

**One pixel grid, two resolutions.** Airbus imagery is about 1.5 m/px and Sentinel-2 is 10 m/px. Instead of training on tiny 10 m tiles, I degrade Airbus to 10 m information content (area-downsample, then upsample back) and upsample Sentinel-2 to the same grid at inference. A ship then covers the same number of pixels in training and production. Labels for ships under 40 m are removed because they can't be seen at 10 m; leaving them in would teach the model to hallucinate.

**F2 over F1.** In dark-vessel search, a missed ship costs more than a false alarm an analyst can dismiss.

**Global assignment, not nearest-neighbour.** In a busy anchorage, greedy matching lets two detections claim the same AIS track. The Hungarian algorithm with a distance gate prevents that. A length-mismatch term breaks ties between a tug and a tanker.

**Asymmetric "missed" logic.** An AIS vessel only counts as undetected if it was over clear water and long enough to be visible at 10 m. Otherwise every bass boat would look like a model failure.

## Limitations / next steps

- **Optical only.** Clouds and night block it. Real systems fuse SAR, which sees through cloud and works at night; xView3-SAR would be the next dataset.
- **Domain gap.** Simulated 10 m isn't real Sentinel-2. Hand-label ~200 Sentinel-2 ship chips, fine-tune, and report the before/after.
- **Timing.** Sentinel-2 revisits every ~5 days, so this is a snapshot, not tracking. Commercial daily imagery (e.g. PlanetScope) closes that gap.
- **AIS coverage.** MarineCadastre is U.S. waters only and is published with a delay.
- **Validation.** "Dark" is a candidate, not a verdict. Each flag still needs analyst review.

## Data

- Airbus Ship Detection Challenge (Kaggle): 192,556 images at 768×768, ships labelled as run-length-encoded masks.
- Sentinel-2 L2A via Microsoft Planetary Computer STAC (free, no key needed for reads).
- MarineCadastre.gov AIS: NOAA / BOEM / USCG, daily GeoParquet named `ais-YYYY-MM-DD.parquet`.
