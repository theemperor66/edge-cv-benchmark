#!/usr/bin/env python3
"""Rank correlation of mAP with latency and energy for the 13 core models (controlled FP32 baseline), percentile bootstrap over configurations (B = 20000, seed 42).
Sources: accuracy_results_val.json + accuracy_corrections.json (mAP at conf 0.25), pi_session_2026-12-22b/analysis_b.json (mean latency, incremental energy). Writes revision/spearman_controlled.json."""
import json, os
import numpy as np
from scipy.stats import spearmanr
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")); X = os.path.join(R, "stages_experiments")
if not os.path.isdir(X): X = os.path.join(R, "results", "reference", "stages_experiments")
acc = json.load(open(f"{X}/stage1_baseline_models/accuracy_results_val.json")); acc.update({k: v for k, v in json.load(open(f"{X}/revision/accuracy_corrections.json")).items() if not k.startswith("_")})
A = json.load(open(f"{X}/pi_session_2026-12-22b/analysis_b.json"))["models"]["phase1"]; M = [m for m in A if ":" not in m]; assert len(M) == 13
a = np.array([round(acc[m]["map_50_95"], 3) for m in M]); out = {}
for name, key in (("latency", "mean_ms"), ("energy", "e_inc")):
    b = np.array([A[m][key]["mean"] for m in M]); g = np.random.default_rng(42); v = []
    for _ in range(20000):
        i = g.integers(0, 13, 13)
        if len(set(a[i])) > 1: v.append(spearmanr(a[i], b[i])[0])
    out[name] = dict(rho=round(float(spearmanr(a, b)[0]), 4), ci=[round(float(x), 4) for x in np.nanpercentile(v, [2.5, 97.5])])
print(json.dumps(out)); json.dump(out, open(f"{X}/revision/spearman_controlled.json", "w"), indent=1)
