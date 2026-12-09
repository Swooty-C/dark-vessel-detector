# Interview notes

## 30-second pitch
"I built a small version of a dark-vessel pipeline. A U-Net trained on Airbus ship imagery runs on free Sentinel-2 scenes of the Houston Ship Channel. Its detections are matched against public AIS, and any ship the satellite sees with no AIS broadcast gets flagged. The hardest part was the 1.5 m to 10 m resolution gap, so I trained at simulated 10 m and measured how much accuracy that costs."

## Why it fits SynMax
- Same structure as their maritime product: imagery plus AIS fusion to find vessels that aren't transmitting.
- Same engineering concerns: large imagery, large AIS tables, compression and storage cost, ML on noisy real-world data.

## Questions to be ready for
| Question | Short answer |
|---|---|
| Why segmentation, not boxes? | Airbus labels are masks. Masks give length, width and heading, and length is used in the AIS match. |
| How did you handle class imbalance? | ~78% of images are empty: I subsample empties and use BCE + Dice loss. |
| How do you know the 10 m model works? | I report native vs simulated scores separately, then check matches against AIS on real Sentinel-2 scenes. AIS acts as free ground truth for the matched ships. |
| False positives? | Mostly piers, platforms and wakes. Handled with an eroded coastline mask, cloud masking, a minimum size, and the score threshold. |
| AIS timing error? | Interpolate between pings around the image time, dead-reckon up to 10 min, and gate at 400 m. |
| How would you scale this globally? | Swap the per-scene loop for a queue of tiles. Imagery is already COG and AIS is already Parquet, so workers read only their window. Partition AIS by date and H3 cell. |
| What would you do next? | SAR fusion (xView3), fine-tuning on real Sentinel-2 chips, and tracking across revisits. |

## Numbers to know cold (fill in after running)
- Object F2 at native / simulated 10 m: ___ / ___
- Percentage of detections matched to AIS: ___
- Compression knee: JPEG quality ___ at ___ bpp
- AIS rows scanned vs kept for one scene: ___ / ___
