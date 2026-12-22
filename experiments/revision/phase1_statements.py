#!/usr/bin/env python3
"""Derived statements for the clean Stage-1 rerun: rank agreement with January, coupling with accuracy, latency regions, Pareto front. Uses analysis_b.json and the corrected accuracies."""
import csv, json, os
from scipy.stats import spearmanr
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "results", "reference")); S1 = f"{R}/stages_experiments/stage1_baseline_models"
A = json.load(open(f"{R}/stages_experiments/pi_session_2026-12-22b/analysis_b.json"))["models"]["phase1"]; acc = json.load(open(f"{S1}/accuracy_results_val.json")); acc.update({k: v for k, v in json.load(open(f"{R}/stages_experiments/revision/accuracy_corrections.json")).items() if not k.startswith("_")})
J = {r["model"]: r for r in csv.DictReader(open(f"{S1}/baseline_fp32_results.csv"))}; M = [m for m in J if A.get(m, {}).get("n_windows")]
lat = {m: A[m]["median_ms"]["mean"] for m in M}; mean = {m: 1000 / A[m]["fps"]["mean"] for m in M}; e = {m: A[m]["e_inc"]["mean"] for m in M}; a = {m: acc[m]["map_50_95"] for m in M}; r = lambda x, y: round(float(spearmanr([x[m] for m in M], [y[m] for m in M]).statistic), 3)
jl, je = {m: float(J[m]["median_latency_ms"]) for m in M}, {m: float(J[m]["energy_per_inference_j"]) for m in M}
out = dict(models=len(M), windows=sum(A[m]["n_windows"] for m in M), rho_latency_january=r(lat, jl), rho_energy_january=r(e, je), rho_map_latency=r(a, mean), rho_map_energy=r(a, e), rho_map_latency_january=r(a, {m: float(J[m]["mean_latency_ms"]) for m in M}), factor=[round(min(jl[m] / lat[m] for m in M), 2), round(max(jl[m] / lat[m] for m in M), 2)],
           nfa1=[m for m in M if mean[m] <= 400], nfa2=[m for m in M if mean[m] < 1000], nfa1_january=[m for m in M if float(J[m]["mean_latency_ms"]) <= 400], nfa2_january=[m for m in M if float(J[m]["mean_latency_ms"]) < 1000],
           pareto_latency=[m for m in sorted(M, key=lat.get) if not any(lat[o] <= lat[m] and a[o] >= a[m] and o != m for o in M)], pareto_3d=[m for m in sorted(M, key=lat.get) if not any(lat[o] <= lat[m] and a[o] >= a[m] and e[o] <= e[m] and o != m for o in M)], throttled=[m for m in M if A[m]["throttled"]],
           half95_latency_pct=round(max(100 * A[m]["median_ms"]["half95"] / lat[m] for m in M if A[m]["median_ms"]["half95"]), 1), half95_energy_pct=round(max(100 * A[m]["e_inc"]["half95"] / e[m] for m in M if A[m]["e_inc"]["half95"]), 1), cv_latency_pct=round(max(A[m]["median_ms"]["cv_pct"] or 0 for m in M), 1), ratio_e=round(max(e.values()) / min(e.values())))
json.dump(out, open(f"{R}/stages_experiments/pi_session_2026-12-22b/phase1_statements.json", "w"), indent=1); [print(k, v) for k, v in out.items()]
