#!/usr/bin/env python3
"""Stage-1 robustness check: same models in three PyTorch 2.7.0 environments (Pi session 22 Dec 2026).
Reads analysis.json (pi_session_analysis.py), baseline_fp32_results.csv, accuracy; writes tabEnvComparison.tex and env_comparison.json."""
import csv, json, os, re, sys
R = os.environ.get("THESIS_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../results/reference"))); D = f"{R}/stages_experiments/pi_session_2026-12-22"
A = json.load(open(f"{D}/analysis.json"))
J = {r["model"]: r for r in csv.DictReader(open(f"{R}/stages_experiments/stage1_baseline_models/baseline_fp32_results.csv"))}
F = {r["model"]: r for r in csv.DictReader(open(f"{R}/stages_experiments/stage2_optimized_models/baseline_yolo26_fp32.csv"))}
MAP = {"mobilenetv3_ssd": None, "yolov5n": .285, "yolov5s": None, "yolov8n": .318, "yolov8s": .399, "yolo12n": .345, "yolo12s": .418, "detr": .416, "rtdetr_l": .510}
acc = json.load(open(f"{R}/stages_experiments/stage1_baseline_models/accuracy_results_val.json"))
def find(o, m):
    if isinstance(o, dict):
        if str(o.get("model") or o.get("model_name")) == m:
            for k in ("map_50_95", "mAP_50_95", "mAP@[.5:.95]", "map", "mAP"):
                if isinstance(o.get(k), (int, float)): return o[k]
        for k, v in o.items():
            if k == m and isinstance(v, dict):
                for q in ("map_50_95", "mAP_50_95", "map", "mAP"):
                    if isinstance(v.get(q), (int, float)): return v[q]
            r = find(v, m)
            if r is not None: return r
    if isinstance(o, list):
        for v in o:
            r = find(v, m)
            if r is not None: return r
    return None
for m in MAP:
    v = find(acc, m)
    if v is not None:
        assert MAP[m] is None or abs(MAP[m] - v) < 6e-4, (m, v, MAP[m]); MAP[m] = v
def g(b, m, k): return ((A.get(b, {}).get(m) or {}).get(k) or {}).get("mean")
N = [("mobilenetv3_ssd", "MobileNetV3-SSD"), ("yolov5n", "YOLOv5n"), ("yolov5s", "YOLOv5s"), ("yolov8n", "YOLOv8n"), ("yolov8s", "YOLOv8s"), ("yolo26n", "YOLO26n"), ("yolo26s", "YOLO26s"), ("yolo12n", "YOLO12n"), ("yolo12s", "YOLO12s"), ("rtdetr_l", "RT-DETR~L"), ("detr", "DETR")]
def ranks(x):
    o = sorted(range(len(x)), key=lambda i: x[i]); r = [0] * len(x)
    for i, j in enumerate(o): r[j] = i + 1
    return r
def rho(x, y):
    a, b = ranks(x), ranks(y); n = len(x); return 1 - 6 * sum((p - q) ** 2 for p, q in zip(a, b)) / (n * (n * n - 1))
T = {}
for m, lab in N:
    ref = J.get(m) or F.get(m)
    T[m] = dict(label=lab, mAP=MAP.get(m), published=float(ref["median_latency_ms"]), published_e=float(ref["energy_per_inference_j"]), session="Jan" if m in J else "Jun",
                default=g("repeats", m, "median_ms"), blas1=g("repeats_blas1", m, "median_ms"), pypi=g("repeats_pypi", m, "median_ms"), blas1_e=g("repeats_blas1", m, "e_inc_j"), pypi_e=g("repeats_pypi", m, "e_inc_j"))
core = [m for m in MAP if T[m]["pypi"] and MAP[m]]
S = {k: rho([MAP[m] for m in core], [T[m][k] for m in core]) for k in ("published", "pypi")} if len(core) > 3 else {}
S["n"] = len(core); S["models"] = core
json.dump(dict(models=T, spearman_map_latency=S), open(f"{D}/env_comparison.json", "w"), indent=1)
de = lambda x, n: "---" if x is None else "\\num{" + f"{x:.{n}f}".replace(".", ",") + "}"
rows = "".join(f"{t['label']} & {de(t['published'], 0)} & {de(t['default'], 0)} & {de(t['blas1'], 0)} & {de(t['pypi'], 0)} & {de(t['published_e'], 2)} & {de(t['blas1_e'], 2)} & {de(t['pypi_e'], 2)} \\\\\n" + ("\\midrule\n" if m in ("yolov8s", "yolo26s") else "") for m, t in T.items())
print(rows); print(S); pass
p = f"{R}/figures/experiments/tabEnvComparison.tex"
if os.path.exists(p):
    t = open(p).read(); i = t.index("\\midrule\n") + 9; j = t.index("\\bottomrule"); open(p, "w").write(t[:i] + rows + t[j:])
