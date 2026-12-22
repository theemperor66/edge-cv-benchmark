#!/usr/bin/env python3
"""Stage-3 indexing overhead: run lengths, frame counts and paired uncertainty (revision Issue 7 / Finding C).

Sources (raw, unchanged):
  * Tab. 18 run      : ~/code/bsc-cv/results/indexing_20260117_123542.csv (5 repetitions x 4 conditions,
                       each repetition = paired det_only / det_idx windows), aggregated copy in
                       stages_experiments/stage3_indexing_measurements/indexing_overhead_pi.csv
  * fixed-frequency  : stages_experiments/stage3_indexing_measurements/cpu_governor_test/indexing_20260118_18*.csv
                       (1 repetition each; 183144 = performance governor, 182823 = ondemand)
Frame counts: the indexing task inserts exactly one record per frame in these runs
(num_detections_inserted / inference_rate_det_idx == window length), hence frames(det_idx) = num_detections_inserted
and window length T = frames / rate. Deterministic (no randomness). Output: stages_experiments/revision/stage3_overhead_stats.json
"""
import os, json, glob
import numpy as np, pandas as pd
from scipy import stats
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
THESIS = os.environ.get("THESIS_ROOT", os.path.join(REPO, "results", "reference"))
CODE = os.path.expanduser(os.environ.get("BSC_CV_ROOT", "~/code/bsc-cv"))
RUN = os.path.join(THESIS, "stages_experiments", "stage3_indexing_measurements", "indexing_20260117_123542.csv")
if not os.path.exists(RUN): RUN = os.path.join(CODE, "results", "indexing_20260117_123542.csv")
AGG = os.path.join(THESIS, "stages_experiments", "stage3_indexing_measurements", "indexing_overhead_pi.csv")
GT = os.path.join(THESIS, "stages_experiments", "stage3_indexing_measurements", "cpu_governor_test")
OUT = os.path.join(THESIS, "stages_experiments", "revision", "stage3_overhead_stats.json")

def tci(x):
    x = np.asarray(x, float); n = len(x)
    if n < 2: return [None, None]
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return [float(x.mean() - h), float(x.mean() + h)]

d = pd.read_csv(RUN); agg = pd.read_csv(AGG)
res = {"source_run": "results/indexing_20260117_123542.csv", "conditions": [], "fixed_frequency": {}}
for (v, r), g in d.groupby(["variant", "resolution"], sort=False):
    g = g.sort_values("repetition")
    one_per_frame = bool(np.allclose(g.inserts_per_sec, g.inference_rate_det_idx))
    frames = g.num_detections_inserted.to_numpy()
    T = frames / g.inference_rate_det_idx.to_numpy()
    dfps = 100 * (g.inference_rate_det_idx - g.inference_rate_det_only) / g.inference_rate_det_only
    dE = 100 * (g.energy_per_inf_det_idx_j - g.energy_per_inf_det_only_j) / g.energy_per_inf_det_only_j
    a = agg[(agg.variant == v) & (agg.resolution == r)].iloc[0]
    res["conditions"].append(dict(
        variant=v, resolution=r, n_rep=int(len(g)), one_record_per_frame=one_per_frame,
        frames_per_window_det_idx=dict(min=int(frames.min()), max=int(frames.max()), mean=float(frames.mean())),
        window_s=dict(min=round(float(T.min()), 2), max=round(float(T.max()), 2)),
        fps_det_only_mean=round(float(g.inference_rate_det_only.mean()), 4),
        fps_det_idx_mean=round(float(g.inference_rate_det_idx.mean()), 4),
        agg_file_fps_det_only=round(float(a.inference_rate_det_only), 4), agg_file_fps_det_idx=round(float(a.inference_rate_det_idx), 4),
        agg_matches_rep_mean=bool(abs(a.inference_rate_det_only - g.inference_rate_det_only.mean()) < 1e-6
                                  and abs(a.inference_rate_det_idx - g.inference_rate_det_idx.mean()) < 1e-6),
        delta_fps_pct_per_rep=[round(float(x), 2) for x in dfps],
        delta_fps_pct_mean=round(float(dfps.mean()), 2), delta_fps_pct_sd=round(float(dfps.std(ddof=1)), 2),
        delta_fps_pct_t95=[round(x, 2) for x in tci(dfps)],
        delta_fps_pct_of_means=round(float(100 * (g.inference_rate_det_idx.mean() / g.inference_rate_det_only.mean() - 1)), 2),
        delta_energy_pct_mean=round(float(dE.mean()), 2), delta_energy_pct_t95=[round(x, 2) for x in tci(dE)],
        energy_det_only_mean_j=round(float(g.energy_per_inf_det_only_j.mean()), 4),
        energy_det_idx_mean_j=round(float(g.energy_per_inf_det_idx_j.mean()), 4)))
for f in sorted(glob.glob(os.path.join(GT, "indexing_20260118_*.csv"))):
    x = pd.read_csv(f).iloc[0]
    res["fixed_frequency"][os.path.basename(f)] = dict(
        n_rep=int(len(pd.read_csv(f))), frames_det_idx=int(x.num_detections_inserted),
        window_s=round(float(x.num_detections_inserted / x.inference_rate_det_idx), 1),
        fps_det_only=round(float(x.inference_rate_det_only), 4), fps_det_idx=round(float(x.inference_rate_det_idx), 4),
        delta_fps_pct=round(float(100 * (x.inference_rate_det_idx / x.inference_rate_det_only - 1)), 3),
        energy_det_only_j=round(float(x.energy_per_inf_det_only_j), 4), energy_det_idx_j=round(float(x.energy_per_inf_det_idx_j), 4),
        delta_energy_pct=round(float(100 * (x.energy_per_inf_det_idx_j / x.energy_per_inf_det_only_j - 1)), 2),
        p_compute_det_only_w=round(float(x.p_compute_det_only_w), 3), p_compute_det_idx_w=round(float(x.p_compute_det_idx_w), 3))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, "w"), indent=2)
print(json.dumps(res, indent=1))
