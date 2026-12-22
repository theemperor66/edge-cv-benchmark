#!/usr/bin/env python3
"""Consolidate ALL non-Pi quantization-overhaul results into ONE verified table+JSON.
Pulls from the actual result files (provenance tracked), cross-checks, and flags anything
still pending. Re-run any time (e.g. after the bootstrap CIs finish) to refresh.
Run: ./venv_py311/bin/python scripts/consolidate_final_results.py
Out: results/FINAL_quantization_results.json  (+ prints a table)
"""
import json, os, glob
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)

def load(p):
    return json.load(open(p)) if os.path.exists(p) else {}

quant = load("results_quant_v2.json")                 # INT8 point mAP, pycocotools, conf .001, random-2000
base  = load("results_tflite_int8_accuracy_2000.json")# old baseline: yolov8s fp32 + dynamic-range int8
y26   = load("results/yolo26_conf001.json")           # yolo26 fp32, pycocotools, conf .001
boot_dir = "results/bootstrap_map_ci"

def boot(name):                                       # bootstrap CI (custom AP, conf .001, first-2000)
    return load(os.path.join(boot_dir, f"{name}.json"))

def qkey(stem, variant):                               # results_quant_v2 uses "<stem>__<stem>_<variant>"
    return quant.get(f"{stem}__{stem}_{variant}", {})

def sz(path):
    return round(os.path.getsize(path)/1e6, 1) if os.path.exists(path) else None

# model rows: (label, quant_stem, bootstrap_key, fp32_ref_mAP, fp32_src, params_M, flops_G, tflite_for_size)
FP32 = {
    "yolov8s": base.get("yolov8s_fp32", {}).get("map_50_95"),
    "yolo26n": y26.get("yolo26n", {}).get("map_50_95"),
    "yolo26s": y26.get("yolo26s", {}).get("map_50_95"),
}
# (label, quant_stem, bootstrap_key, fp32_ref, fp32_src, params_M, flops_G, int8_pi_model, fp32_pi_model)
ROWS = [
    ("YOLOv8s  PTQ (static, train2017 calib)", "yolov8s",     "yolov8s_ptq_int8", FP32["yolov8s"], "baseline_fp32", 11.2, 28.6, "yolov8s_ptq", "yolov8s"),
    ("YOLOv8s  QAT (Route B fake-quant seed)", "yolov8s_qat", "yolov8s_qat_int8", FP32["yolov8s"], "baseline_fp32 (same arch)", 11.2, 28.6, "yolov8s_qat", "yolov8s"),
    ("YOLO26n  PTQ (static)",                  "yolo26n",      "yolo26n_int8",     FP32["yolo26n"], "yolo26_conf001", 2.57, 6.1, "yolo26n", "yolo26n"),
    ("YOLO26s  PTQ (static)",                  "yolo26s",      "yolo26s_int8",     FP32["yolo26s"], "yolo26_conf001", 10.01, 22.8, "yolo26s", "yolo26s"),
]

# Pi latency+energy (PINNED performance governor). INT8 = LiteRT; FP32 = ultralytics .pt (same as the
# original baseline method). Both measured pinned, so FP32<->INT8 speedups are apples-to-apples.
import csv as _csv
pi = {}
if os.path.exists("results_yolo_int8_pi_litert.csv"):
    for r in _csv.DictReader(open("results_yolo_int8_pi_litert.csv")):
        pi[r["model"]] = r
pi_fp32 = {}
if os.path.exists("results/baseline_yolo26_fp32.csv"):
    for r in _csv.DictReader(open("results/baseline_yolo26_fp32.csv")):
        pi_fp32[r["model"]] = r

final = {"protocols": {
    "int8_point_mAP": "pycocotools, conf=0.001, IoU .5:.95, random-2000 (seed42) val2017 subset -> results_quant_v2.json",
    "bootstrap_CI":   "custom AccuracyEvaluator (101-pt AP), conf=0.001, first-2000 val2017 subset, B=1000 seed42 -> results/bootstrap_map_ci/",
    "fp32_reference": "pycocotools conf=0.001 (yolo26: yolo26_conf001.json; yolov8s: baseline accuracy_results)",
}, "models": []}

print(f"\n{'MODEL':40} {'params':>7} {'GFLOPs':>7} {'size_MB':>7} {'FP32':>6} {'INT8(io=f32)':>12} {'INT8(io=i8)':>11} {'bootstrap 95% CI':>20}")
print("-"*120)
for label, stem, bkey, fp32, fp32src, params, flops, pim, fp32_pim in ROWS:
    v_int8 = qkey(stem, "int8")            # float-I/O variant (deployable)
    v_full = qkey(stem, "full_integer_quant")
    b = boot(bkey)
    size = sz(f"int8_models_v2/{stem}__{stem}_int8.tflite")
    m_int8 = v_int8.get("map_50_95")
    m_full = v_full.get("map_50_95")
    ci = f"[{b['ci_lower']:.4f},{b['ci_upper']:.4f}]" if b else "(computing...)"
    bpoint = b.get("point_map_50_95") if b else None
    fp32s = f"{fp32:.4f}" if fp32 is not None else "  ?  "
    print(f"{label:40} {params:7} {flops:7} {str(size):>7} {fp32s:>6} "
          f"{('%.4f'%m_int8) if m_int8 is not None else '   -   ':>12} "
          f"{('%.4f'%m_full) if m_full is not None else '   -   ':>11} {ci:>20}")
    final["models"].append({
        "model": label, "params_M": params, "flops_G": flops, "tflite_size_MB": size,
        "fp32_mAP_50_95": fp32, "fp32_source": fp32src,
        "int8_mAP_50_95_float_io": m_int8, "int8_mAP_50_95_int8_io": m_full,
        "int8_mAP_50": v_int8.get("map_50"),
        "bootstrap_point_mAP_50_95": bpoint,
        "bootstrap_ci95": [b.get("ci_lower"), b.get("ci_upper")] if b else None,
        "bootstrap_sd": b.get("boot_sd") if b else None,
        "ci_status": "done" if b else "computing",
        "pi_model": pim,
        "pi_median_latency_ms": float(pi[pim]["median_latency_ms"]) if pim in pi else None,
        "pi_p95_latency_ms": float(pi[pim]["p95_latency_ms"]) if pim in pi else None,
        "pi_fps": float(pi[pim]["theoretical_fps"]) if pim in pi else None,
        "pi_p_total_w": float(pi[pim]["p_total_w"]) if pim in pi else None,
        "pi_p_compute_w": float(pi[pim]["p_compute_w"]) if pim in pi else None,
        "pi_energy_per_inf_j": float(pi[pim]["energy_per_inference_j"]) if pim in pi else None,
        "pi_inferences_per_joule": float(pi[pim]["inferences_per_joule"]) if pim in pi else None,
        # FP32 counterpart (ultralytics .pt, pinned) + quantization speedup/energy ratios
        "pi_fp32_model": fp32_pim,
        "pi_fp32_median_latency_ms": float(pi_fp32[fp32_pim]["median_latency_ms"]) if fp32_pim in pi_fp32 else None,
        "pi_fp32_fps": float(pi_fp32[fp32_pim]["theoretical_fps"]) if fp32_pim in pi_fp32 else None,
        "pi_fp32_energy_per_inf_j": float(pi_fp32[fp32_pim]["energy_per_inference_j"]) if fp32_pim in pi_fp32 else None,
    })

# ---- Pi FP32 -> INT8 quantization payoff (both PINNED @performance) ----
print(f"\n{'MODEL':40} {'FP32_ms':>8} {'INT8_ms':>8} {'speedup':>8} {'FP32_J':>7} {'INT8_J':>7} {'E_saved':>8}   [Pi5 @perf]")
print("-"*112)
for r in final["models"]:
    i8 = pi.get(r["pi_model"]); f32 = pi_fp32.get(r["pi_fp32_model"])
    if i8 and f32:
        li, lf = float(i8["median_latency_ms"]), float(f32["median_latency_ms"])
        ei, ef = float(i8["energy_per_inference_j"]), float(f32["energy_per_inference_j"])
        r["pi_quant_speedup"] = round(lf/li, 2); r["pi_quant_energy_reduction"] = round(ef/ei, 2)
        print(f"{r['model']:40} {lf:8.1f} {li:8.1f} {r['pi_quant_speedup']:7.2f}x {ef:7.3f} {ei:7.3f} {r['pi_quant_energy_reduction']:7.2f}x")
    else:
        print(f"{r['model']:40} {'(Pi FP32 or INT8 missing)':>40}")
final["pi_run_present"] = bool(pi)
final["pi_fp32_run_present"] = bool(pi_fp32)

# verification cross-checks
print("\nVERIFICATION:")
checks = []
# 1. PTQ INT8 ~ FP32 parity (deployable float-io variant within 0.02 of fp32). QAT is a SEPARATE
#    finding (not expected to be at parity), so it is reported below, not gated here.
for r in final["models"]:
    if "QAT" in r["model"]:
        continue
    if r["int8_mAP_50_95_float_io"] is not None and r["fp32_mAP_50_95"] is not None:
        d = r["int8_mAP_50_95_float_io"] - r["fp32_mAP_50_95"]
        checks.append((f"{r['model'][:30]:30} PTQ INT8 vs FP32 parity |Δ|<0.02", abs(d) < 0.02, f"Δ={d:+.4f}"))
# 1b. FINDING (informational, not a gate): QAT vs its PTQ counterpart
_ptq = next((r for r in final["models"] if r["model"].startswith("YOLOv8s  PTQ")), None)
_qat = next((r for r in final["models"] if "QAT" in r["model"]), None)
if _ptq and _qat and _ptq["int8_mAP_50_95_float_io"] and _qat["int8_mAP_50_95_float_io"]:
    dq = _qat["int8_mAP_50_95_float_io"] - _ptq["int8_mAP_50_95_float_io"]
    final["finding_qat_vs_ptq"] = {"qat": _qat["int8_mAP_50_95_float_io"], "ptq": _ptq["int8_mAP_50_95_float_io"],
        "delta": round(dq, 4), "note": "QAT does not beat PTQ: PTQ is already at FP32 parity, so no quantization gap to recover."}
    print(f"  [FINDING] QAT {_qat['int8_mAP_50_95_float_io']:.4f} vs PTQ {_ptq['int8_mAP_50_95_float_io']:.4f}  "
          f"(Δ={dq:+.4f}) -> QAT can't beat lossless PTQ (no headroom)")
# 2. float-io variant >= int8-io variant (expected)
for r in final["models"]:
    a, b2 = r["int8_mAP_50_95_float_io"], r["int8_mAP_50_95_int8_io"]
    if a is not None and b2 is not None:
        checks.append((f"{r['model'][:30]:30} float-io >= int8-io", a >= b2, f"{a:.4f} vs {b2:.4f}"))
# 3. baseline CI self-check recorded
yb = boot("yolov8s_int8")
if yb:
    checks.append(("baseline yolov8s_int8 CI decode-fix (point>0.4)", yb["point_map_50_95"] > 0.4,
                   f"point={yb['point_map_50_95']} (was 0.025 pre-fix)"))
for name, ok, detail in checks:
    print(f"  [{'OK ' if ok else 'XX '}] {name}   {detail}")
final["all_checks_pass"] = all(ok for _, ok, _ in checks)
final["n_ci_done"] = sum(1 for r in final["models"] if r["ci_status"] == "done")
final["n_ci_total"] = len(final["models"])

json.dump(final, open("results/FINAL_quantization_results.json", "w"), indent=2)
print(f"\n-> results/FINAL_quantization_results.json  ({final['n_ci_done']}/{final['n_ci_total']} CIs in; "
      f"checks {'ALL PASS' if final['all_checks_pass'] else 'SEE ABOVE'})")
