# Validity analyses

Analyses that quantify uncertainty and external validity. These are
hardware-independent and run on the control host (`requirements/base.txt`). They
read the per-model result files (see `results/reference/`) and write under
`results/`.

| Script | Role |
|--------|------|
| `bootstrap_map_ci.py` | Bootstrap 95% CI for mAP@[0.5:0.95] on the fixed 2000-image subset |
| `litcompare_conf001.py` | Re-evaluates Stage-1 mAP at the literature operating point (conf 0.001) |
| `yolo26_conf001.py` | Same, for the YOLO26 n/s models |
| `ann_scaling_offpi.py` | Approximate (HNSW) vs exact nearest-neighbour scaling (illustrative, off-device) |
| `recalibrate_mobilevit_accuracy.py` | MobileViTv2-SSD operating-point recalibration |
