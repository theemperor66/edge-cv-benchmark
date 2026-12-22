#!/usr/bin/env python3
"""Analysis of the Pi session of 22 December 2026 (stages_experiments/pi_session_2026-12-22).
Rules (fixed before data collection): windows with an active firmware flag (undervoltage/throttling) are excluded from the main
values and listed separately; first unflagged attempt per round and condition counts. CI: t-interval over rounds (n = windows).
Energy: e_inf_j = total (mean meter reading in the window * window / inferences); e_inc_j = above idle, the definition used in the thesis."""
import json, sys, os, math, statistics as st, csv
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/reference/stages_experiments/pi_session_2026-12-22")
T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
S = [json.loads(l) for l in open(f"{D}/steps.jsonl")]
P = [(float(r["t_host"]), float(r["power_w"])) for r in csv.DictReader(open(f"{D}/power.csv"))]
def ci(x):
    x = [v for v in x if v is not None]
    if not x: return None
    m = st.mean(x); h = T.get(len(x) - 1, 1.96) * st.stdev(x) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
    return dict(mean=m, lo=m - h, hi=m + h, n=len(x))
for s in S:
    if not s.get("t0") or not s.get("t1"): continue
    a, b = s["t0"] - s["clock_offset_s"], s["t1"] - s["clock_offset_s"]
    p = [w for t, w in P if a <= t <= b]; s["n_power"] = len(p); s["power_w"] = st.mean(p) if p else None
    if s.get("n") and p: s["e_inf_j"] = s["power_w"] * s["window_s"] / s["n"]
    if s.get("samples_ms"): s["median_ms"] = st.median(s["samples_ms"])
_I = {}
for s in S:
    if s["kind"] == "idle" and s.get("power_w"): _I.setdefault((s["governor"], s.get("block")), []).append(s["power_w"])
for s in S:  # incremental energy as defined in the thesis: (P_total - P_idle) * t / n, idle mean of the same block and governor
    q = (s["governor"], s.get("block"))
    if s.get("e_inf_j") and q in _I: s["e_inc_j"] = (s["power_w"] - st.mean(_I[q])) * s["window_s"] / s["n"]
def pick(block, **f):
    """first unflagged attempt per round; second value: all flagged windows"""
    q = [s for s in S if s.get("block") == block and s.get("ok") and all(s.get(k) == v for k, v in f.items())]
    good = {}
    for s in q:
        if not s["flagged"]: good.setdefault(s["round"], s)
    return good, [s for s in q if s["flagged"]]
R = {}
def row(s): return {k: ci([x.get(k) for x in s]) for k in ("fps", "median_ms", "power_w", "e_inf_j", "e_inc_j")}
C = {"fp32_pytorch_condaforge": ("yolov8s", "fp32", "cf"), "fp32_pytorch_pypi": ("yolov8s", "fp32", "pypi"), "fp32_litert": ("yolov8s", "tflite", "cf"), "int8_litert": ("yolov8s_ptq", "int8", "cf")}
for b in ("speedup", "speedup18"):
    R[b] = {}
    G = {k: pick(b, model=m, variant=v, py=p) for k, (m, v, p) in C.items()}
    for k, (g, fl) in G.items(): R[b][k] = dict(valid=row(list(g.values())), flagged=dict(n=len(fl), **row(fl)))
    def ratio(x, y, f):
        rs = sorted(set(G[x][0]) & set(G[y][0])); return ci([G[x][0][r][f] / G[y][0][r][f] for r in rs if G[x][0][r].get(f) and G[y][0][r].get(f)])
    R[b]["ratios"] = {f"{x}/{y}": dict(latency=ratio(x, y, "median_ms"), energy=ratio(x, y, "e_inc_j"), energy_total=ratio(x, y, "e_inf_j")) for x, y in (("fp32_pytorch_condaforge", "int8_litert"), ("fp32_pytorch_pypi", "int8_litert"), ("fp32_pytorch_condaforge", "fp32_litert"), ("fp32_pytorch_pypi", "fp32_litert"), ("fp32_litert", "int8_litert"), ("fp32_pytorch_condaforge", "fp32_pytorch_pypi"))}
# equal thread counts (Ultralytics runs PyTorch with 3 threads, LiteRTDetector uses 4)
Q = {"fp32_pytorch_3t": ("yolov8s", "fp32", 3), "fp32_pytorch_4t": ("yolov8s", "fp32", 4), "fp32_litert_3t": ("yolov8s", "tflite", 3), "int8_litert_3t": ("yolov8s_ptq", "int8", 3)}
for tb in ("threads", "threads12"):
    H = {k: pick(tb, model=m, variant=v, threads=n) for k, (m, v, n) in Q.items()}
    R[tb] = {k: dict(valid=row(list(g.values())), flagged=dict(n=len(f), **row(f))) for k, (g, f) in H.items()}
    def r3(x, y, f):
        rs = sorted(set(H[x][0]) & set(H[y][0])); return ci([H[x][0][r][f] / H[y][0][r][f] for r in rs if H[x][0][r].get(f) and H[y][0][r].get(f)])
    R[tb]["ratios"] = {f"{x}/{y}": dict(latency=r3(x, y, "median_ms"), energy=r3(x, y, "e_inc_j"), energy_total=r3(x, y, "e_inf_j")) for x, y in (("fp32_pytorch_3t", "int8_litert_3t"), ("fp32_pytorch_3t", "fp32_litert_3t"), ("fp32_litert_3t", "int8_litert_3t"), ("fp32_pytorch_3t", "fp32_pytorch_4t"))}
R["indexing"] = {}
for c in ("noise", "real"):
    a, fa = pick("indexing", cond=c, kind="throughput"); b, fb = pick("indexing", cond=c, kind="indexing"); rs = sorted(set(a) & set(b))
    R["indexing"][c] = dict(pairs=len(rs), flagged=len(fa) + len(fb), detection=row([a[r] for r in rs]), with_db=row([b[r] for r in rs]),
        dfps_pct=ci([100 * (b[r]["fps"] / a[r]["fps"] - 1) for r in rs]), dlat_ms=ci([b[r]["window_s"] / b[r]["n"] * 1e3 - a[r]["window_s"] / a[r]["n"] * 1e3 for r in rs]),
        denergy_pct=ci([100 * (b[r]["e_inf_j"] / a[r]["e_inf_j"] - 1) for r in rs if a[r].get("e_inf_j") and b[r].get("e_inf_j")]),
        denergy_inc_pct=ci([100 * (b[r]["e_inc_j"] / a[r]["e_inc_j"] - 1) for r in rs if a[r].get("e_inc_j") and b[r].get("e_inc_j")]), dpower_w=ci([b[r]["power_w"] - a[r]["power_w"] for r in rs if a[r].get("power_w") and b[r].get("power_w")]),
        ms_per_record=ci([(b[r]["window_s"] / b[r]["n"] - a[r]["window_s"] / a[r]["n"]) * 1e3 * b[r]["n"] / b[r]["records"] for r in rs]),
        records_per_frame=ci([b[r]["records"] / b[r]["n"] for r in rs]), db_size_mb=ci([b[r]["db_size_mb"] for r in rs]),
        by_order={o: ci([100 * (b[r]["fps"] / a[r]["fps"] - 1) for r in rs if r % 2 == i]) for i, o in enumerate(("detection_first", "db_first"))})
R["governor"] = {}
for g in ("ondemand", "performance"):
    w, f = pick("governor", kind="throughput", governor=g); idl = [s for s in S if s.get("block") == "governor" and s["kind"] == "idle" and s["governor"] == g]
    R["governor"][g] = dict(load=row(list(w.values())), idle_w=ci([s.get("power_w") for s in idl]), flagged=len(f))
for b in ("longrun", "longrun18"):
    for s in [s for s in S if s.get("block") == b and s["kind"] == "indexing" and s.get("ok")]:
        x = s.get("samples_ms") or []; k = len(x) // 6
        z = [q for q in (l.strip().split(",") for l in open(f"{D}/pi_state.csv")) if len(q) == 5 and s["t0"] <= float(q[0]) <= s["t1"]]
        fl = [float(q[0]) - s["t0"] for q in z if int(q[3], 16) & 0xF]
        R[b] = dict(window_s=s["window_s"], n=s["n"], fps=s["fps"], power_w=s.get("power_w"), e_inf_j=s.get("e_inf_j"), temp_max=s.get("temp_max"), first_flag_after_s=min(fl) if fl else None, share_flagged_pct=100 * len(fl) / max(1, len(z)), share_thermal_pct=100 * sum(bool(int(q[3], 16) & 8) for q in z) / max(1, len(z)), share_undervolt_pct=100 * sum(bool(int(q[3], 16) & 1) for q in z) / max(1, len(z)), arm_mhz_mean=s.get("arm_mhz_mean"), sysfs_mhz_min=min((int(q[2]) / 1000 for q in z), default=None), records=s["records"], db_size_mb=s["db_size_mb"], median_ms_by_sixth=str([round(st.median(x[i * k:(i + 1) * k]), 1) for i in range(6)]) if k else None)
for b in ("repeats", "repeats_pypi", "repeats_blas1"):
    R[b] = {}
    for m in sorted({s["model"] for s in S if s.get("block") == b and s.get("model")}):
        g, f = pick(b, model=m); v = list(g.values()); fps = [x["fps"] for x in v]
        fv = [s for s in S if s.get("block") == b and s.get("model") == m and s.get("ok")]
        R[b][m] = dict(row(v), cv_fps_pct=100 * st.stdev(fps) / st.mean(fps) if len(fps) > 1 else None, flagged=len(f), all_attempts=row(fv))
for c, b in (("default", "repeats"), ("blas1", "repeats_blas1"), ("pypi", "repeats_pypi")):  # DETR: 12 s windows
    g, f = pick("detr_short", cond=c); v = list(g.values())
    if v or f: R[b]["detr"] = dict(row(v), cv_fps_pct=100 * st.stdev([x["fps"] for x in v]) / st.mean([x["fps"] for x in v]) if len(v) > 1 else None, flagged=len(f), all_attempts=row(v + f))
R["yolo26"] = {}
for m in ("yolo26n", "yolo26s"):
    G6 = {k: pick("yolo26", model=m, variant=v, threads=n) for k, v, n in (("fp32_pytorch_3t", "fp32", 3), ("fp32_litert_3t", "tflite", 3), ("int8_litert_3t", "int8", 3), ("int8_litert_4t", "int8", 4))}
    def r6(x, y, f):
        rs = sorted(set(G6[x][0]) & set(G6[y][0])); return ci([G6[x][0][r][f] / G6[y][0][r][f] for r in rs if G6[x][0][r].get(f) and G6[y][0][r].get(f)])
    R["yolo26"][m] = {k: dict(valid=row(list(g.values())), flagged=dict(n=len(f))) for k, (g, f) in G6.items()}
    R["yolo26"][m]["ratios"] = {f"{x}/{y}": dict(latency=r6(x, y, "median_ms"), energy=r6(x, y, "e_inc_j")) for x, y in (("fp32_pytorch_3t", "fp32_litert_3t"), ("fp32_litert_3t", "int8_litert_3t"), ("fp32_pytorch_3t", "int8_litert_3t"), ("fp32_pytorch_3t", "int8_litert_4t"))}
R["idle_w_by_block"] = {f"{b}/{g}": ci(v) for (g, b), v in _I.items()}
R["idle_performance_w"] = ci([s.get("power_w") for s in S if s["kind"] == "idle" and s.get("block") in ("speedup", "threads", "threads12", "indexing")])
R["quality"] = dict(windows=sum(1 for s in S if s["kind"] in ("throughput", "indexing")), flagged=sum(1 for s in S if s["kind"] in ("throughput", "indexing") and s.get("flagged")), failed=sum(1 for s in S if s.get("ok") is False), power_readings=len(P), min_readings_per_window=min((s["n_power"] for s in S if s.get("n_power") is not None and s["kind"] != "end"), default=None))
json.dump(R, open(f"{D}/analysis.json", "w"), indent=1)
def show(o, ind=0):
    for k, v in o.items():
        if isinstance(v, dict) and set(v) == {"mean", "lo", "hi", "n"}: print(" " * ind + f"{k}: {v['mean']:.4g} [{v['lo']:.4g}; {v['hi']:.4g}] n={v['n']}")
        elif isinstance(v, dict): print(" " * ind + f"{k}:"); show(v, ind + 2)
        elif v is not None: print(" " * ind + f"{k}: {v}")
show(R)
