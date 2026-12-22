#!/usr/bin/env python3
"""Precision of the single-run hardware measurements, computed from existing raw data only (revision Tier-1 step 5).

Inputs (unchanged raw artefacts):
  * stages_experiments/stage1_baseline_models/baseline_fp32_results.csv  (Stage 1, 13 core models, 100 iterations each)
  * ~/code/bsc-cv/results/indexing_20260117_123542.csv                    (Stage 3, YOLOv8s, 5 repetitions x 4 conditions)
  * stages_experiments/stage2_optimized_models/performance_litert_pi.csv  (2026-01-16) and
    stages_experiments/stage2_optimized_models/results_yolo_int8_pi_litert.csv (2026-06-23): same YOLOv8s INT8 file
Outputs: stages_experiments/revision/measurement_precision.json. Deterministic, no randomness, no new measurements.
"""
import os, json
import numpy as np, pandas as pd
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
T = os.environ.get("THESIS_ROOT", os.path.join(REPO, "results", "reference"))
CODE = os.path.expanduser(os.environ.get("BSC_CV_ROOT", "~/code/bsc-cv"))
N_ITER = 100  # Stage-1 measurement iterations per model (Tab. reproducibility checklist)
b = pd.read_csv(os.path.join(T, "stages_experiments/stage1_baseline_models/baseline_fp32_results.csv"))
b["cv_pct"] = 100 * b.std_latency_ms / b.mean_latency_ms
b["sem_pct"] = b.cv_pct / np.sqrt(N_ITER)
ssd = b.model.str.contains("ssd")
b["rate_vs_latency_pct"] = 100 * (b.inference_rate / (1000.0 / b.mean_latency_ms) - 1)  # energy-window run vs latency run
_run = os.path.join(T, "stages_experiments/stage3_indexing_measurements/indexing_20260117_123542.csv")
d = pd.read_csv(_run if os.path.exists(_run) else os.path.join(CODE, "results/indexing_20260117_123542.csv"))
g = d.groupby(["variant", "resolution"])
rep_fps = g.inference_rate_det_only.agg(lambda x: 100 * x.std(ddof=1) / x.mean())
rep_e = g.energy_per_inf_det_only_j.agg(lambda x: 100 * x.std(ddof=1) / x.mean())
out = {
  "stage1_within_run": {
    "n_iter": N_ITER,
    "per_model": {r.model: {"cv_pct": round(r.cv_pct, 3), "sem_pct": round(r.sem_pct, 3)} for r in b.itertuples()},
    "cv_pct_range_non_ssd": [round(b[~ssd].cv_pct.min(), 3), round(b[~ssd].cv_pct.max(), 3)],
    "cv_pct_range_ssd": [round(b[ssd].cv_pct.min(), 3), round(b[ssd].cv_pct.max(), 3)],
    "sem_pct_max": round(b.sem_pct.max(), 3),
    "n_non_ssd": int((~ssd).sum()), "n_ssd": int(ssd.sum()),
    "energy_run_rate_vs_latency_run_pct_range": [round(b.rate_vs_latency_pct.min(), 3), round(b.rate_vs_latency_pct.max(), 3)],
  },
  "stage3_between_repetitions": {
    "model": sorted(d.model_name.unique().tolist()), "n_rep": int(d.repetition.nunique()),
    "cv_fps_det_only_pct": {f"{v}_{r}": round(x, 3) for (v, r), x in rep_fps.items()},
    "cv_energy_det_only_pct": {f"{v}_{r}": round(x, 3) for (v, r), x in rep_e.items()},
    "cv_fps_range_pct": [round(rep_fps.min(), 3), round(rep_fps.max(), 3)],
    "cv_energy_range_pct": [round(rep_e.min(), 3), round(rep_e.max(), 3)],
  },
}
p1 = pd.read_csv(os.path.join(T, "stages_experiments/stage2_optimized_models/performance_litert_pi.csv"))
p2 = pd.read_csv(os.path.join(T, "stages_experiments/stage2_optimized_models/results_yolo_int8_pi_litert.csv"))
a = p1[(p1.model == "yolov8s") & (p1.variant == "int8")].iloc[0]; c = p2[p2.model == "yolov8s"].iloc[0]
out["int8_cross_session_control"] = {
  "file": "same YOLOv8s INT8 (dynamic-range) TFLite file",
  "jan": {"timestamp": a.timestamp, "median_latency_ms": round(a.median_latency_ms, 2), "energy_per_inference_j": round(a.energy_per_inference_j, 3), "p_base_w": round(a.p_base_w, 2)},
  "jun": {"timestamp": c.timestamp, "median_latency_ms": round(c.median_latency_ms, 2), "energy_per_inference_j": round(c.energy_per_inference_j, 3), "p_base_w": round(c.p_base_w, 2)},
  "median_latency_diff_pct": round(100 * (c.median_latency_ms / a.median_latency_ms - 1), 3),
  "energy_diff_pct": round(100 * (c.energy_per_inference_j / a.energy_per_inference_j - 1), 2)}
os.makedirs(os.path.join(T, "stages_experiments/revision"), exist_ok=True)
json.dump(out, open(os.path.join(T, "stages_experiments/revision/measurement_precision.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out["stage1_within_run"].items() if k != "per_model"}, indent=1))
print(json.dumps({k: v for k, v in out["stage3_between_repetitions"].items() if "range" in k}, indent=1))
print(json.dumps(out["int8_cross_session_control"], indent=1))
