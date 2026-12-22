#!/usr/bin/env python3
"""Percentile bootstrap CI of the Stage-1 Spearman rank correlations (13 core models), first baseline run.

The values reported in the thesis use the controlled runs, see spearman_controlled.py. Resampling unit = configuration (13 rows of baseline_fp32_results.csv + accuracy_results_val.json),
B = 20000, seed 42, numpy default_rng; resamples with an undefined rho (constant ranks) are skipped and counted.
Output: stages_experiments/revision/spearman_bootstrap.json
"""
import os, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
T = os.environ.get("THESIS_ROOT", os.path.join(REPO, "results", "reference"))
S1 = os.path.join(T, "stages_experiments", "stage1_baseline_models")
b = pd.read_csv(os.path.join(S1, "baseline_fp32_results.csv"))
acc = json.load(open(os.path.join(S1, "accuracy_results_val.json")))
acc.update({k: v for k, v in json.load(open(os.path.join(T, "stages_experiments", "revision", "accuracy_corrections.json"))).items() if not k.startswith("_")})  # colour-channel fix
m = np.array([acc[x]["map_50_95"] for x in b.model]); lat = b.mean_latency_ms.to_numpy(); en = b.energy_per_inference_j.to_numpy()
B, rng = 20000, np.random.default_rng(42)
out = {"n": int(len(b)), "B": B, "seed": 42}
for name, y in [("map_vs_latency", lat), ("map_vs_energy", en)]:
    rho = float(spearmanr(m, y).statistic); bs = []; skipped = 0
    for _ in range(B):
        i = rng.integers(0, len(m), len(m))
        r = spearmanr(m[i], y[i]).statistic
        if np.isnan(r): skipped += 1; continue
        bs.append(r)
    bs = np.array(bs)
    out[name] = {"rho": round(rho, 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)], "skipped": skipped}
json.dump(out, open(os.path.join(T, "stages_experiments", "revision", "spearman_bootstrap.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
