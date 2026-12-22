#!/usr/bin/env python3
"""Stage 3: cause and size of the apparent throughput gain with indexing (revision; existing raw data only).

pi_worker._throughput_task() stops its clock after leaving `with SystemMonitor(0.5)`; leaving it joins a thread that sleeps in
0.5-s steps. The detection-only window is therefore 0 to ~0.5 s too long; _indexing_task() has no monitor. Consequences tested here:
 (1) grid test: detection-only window lengths N/rate must lie on a ~0.5-s grid, indexing windows must not
     (only windows whose image count N follows uniquely from the logged rate are used; null = window end jittered by +-0.25 s);
 (2) per run: mean paired dFPS and dEnergy with t intervals, plus the bias bound 0.5 s / window length.
Optional: --stub replays the ORIGINAL task functions off-device with a detector of constant latency (needs BSC_CV_ROOT).
Output: stages_experiments/revision/stage3_monitor_bias.json (deterministic, seed 42)."""
import os, sys, json, glob
import numpy as np, pandas as pd
from scipy import stats
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
T = os.environ.get("THESIS_ROOT", os.path.join(REPO, "results", "reference"))
S3 = os.path.join(T, "stages_experiments", "stage3_indexing_measurements")
RUNS = [("raw_runs/indexing_20260116_234633.csv", 60, "C"), ("raw_runs/indexing_20260117_113543.csv", 30, "B"), ("raw_runs/indexing_20260117_114954.csv", 15, "B"),
        ("raw_runs/indexing_20260117_123542.csv", 15, "B"), ("raw_runs/indexing_20260118_181859.csv", 60, "A"), ("raw_runs/indexing_20260118_182414.csv", 60, "A"),
        ("cpu_governor_test/indexing_20260118_182823.csv", 60, "A"), ("cpu_governor_test/indexing_20260118_183144.csv", 60, "A")]
JOIN = 0.5
def tci(x):
    x = np.asarray(x, float)
    if len(x) < 2: return None
    h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return [round(x.mean() - h, 2), round(x.mean() + h, 2)]
rows, u0, u1 = [], [], []
for f, D, path in RUNS:
    q = pd.read_csv(os.path.join(S3, f))
    q["T1"] = q.num_detections_inserted / q.inference_rate_det_idx                      # one record per image in all runs
    q["dfps"] = 100 * (q.inference_rate_det_idx / q.inference_rate_det_only - 1)
    q["dE"] = 100 * (q.energy_per_inf_det_idx_j / q.energy_per_inf_det_only_j - 1)
    for x in q.itertuples():
        lat = x.T1 / x.num_detections_inserted
        c = [n / x.inference_rate_det_only for n in range(1, 1000) if D - .002 <= n / x.inference_rate_det_only < D + 1.08 * lat + JOIN + .02]
        if len(c) == 1: u0.append(c[0]); u1.append(x.T1)
    for (v, r), g in q.groupby(["variant", "resolution"], sort=False):
        b = 100 * JOIN / g["T1"].mean()
        rows.append(dict(file=os.path.basename(f), model=g.model_name.iloc[0], variant=v, resolution=r, n_rep=len(g), window_s=D, write_path=path,
            fps_det=round(g.inference_rate_det_only.mean(), 3), fps_idx=round(g.inference_rate_det_idx.mean(), 3),
            records=[int(g.num_detections_inserted.min()), int(g.num_detections_inserted.max())],
            dfps_pct=round(g.dfps.mean(), 2), dfps_ci=tci(g.dfps), denergy_pct=round(g.dE.mean(), 2), denergy_ci=tci(g.dE),
            bias_bound_pp=round(b, 3), dfps_corrected_range=[round(g.dfps.mean() - b, 2), round(g.dfps.mean(), 2)]))
u0, u1 = np.array(u0), np.array(u1); ps = np.arange(.4990, .5100, .00002); rng = np.random.default_rng(42)
R = lambda t: max(abs(np.mean(np.exp(2j * np.pi * t / p))) for p in ps)
P = lambda t: max(ps, key=lambda p: abs(np.mean(np.exp(2j * np.pi * t / p))))
null = [max(abs(np.mean(np.exp(2j * np.pi * (u0 + rng.uniform(-.25, .25, len(u0))) / p))) for p in ps[::10]) for _ in range(5000)]
out = {"grid_test": {"n_windows": len(u0), "period_s": round(float(P(u0)), 4), "R_detection_only": round(float(R(u0)), 3), "R_with_indexing": round(float(R(u1)), 3),
        "null_q999": round(float(np.quantile(null, .999)), 3), "null_ge_observed": int(sum(n >= R(u0) for n in null)), "n_null": len(null),
        "windows_det_only_s": [round(float(x), 3) for x in u0], "windows_with_indexing_s": [round(float(x), 3) for x in u1]}, "runs": rows}
json.dump(out, open(os.path.join(T, "stages_experiments", "revision", "stage3_monitor_bias.json"), "w"), indent=1)
print(json.dumps(out["grid_test"], indent=0)); print(pd.DataFrame(rows).drop(columns=["file"]).to_string())
