#!/usr/bin/env python3
"""mAP and paired bootstrap for the models exported on 22 Dec 2026 with onnx2tf 2.6.9 (direct backend).
Same evaluator, subset (first 2000 val2017 ids), threshold (0.001), NMS-IoU (0.6) and resampling (seed 42, B = 1000) as paired_bootstrap_map.py.
Usage: eval_new_exports.py <model>:<fp32|int8> [...]   |   eval_new_exports.py analyze
"""
import sys, os, glob, json, importlib.util as ilu, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); s = ilu.spec_from_file_location("pb", os.path.join(H, "paired_bootstrap_map.py")); pb = ilu.module_from_spec(s); s.loader.exec_module(pb)
EXP = os.path.join(pb.CODE, "export_yolo12"); MODELS = ["yolov5nu", "yolov5su", "yolov8n", "yolov8s", "yolo12n", "yolo12s", "yolo26n", "yolo26s"]
def path(m, v):                      # FP32 and static INT8 with separate outputs (boxes normalised, scores); decoding in the head stays in float
    return f"{EXP}/{m}_s/{m}_s_float32.tflite" if v == "fp32" else f"{EXP}/{m}_{v}_int8.tflite"
for m in MODELS:
    for v in ("fp32", "dyn", "static", "mmfp"): pb.ARMS[f"{m}_v2_{v}"] = (f"{m} {v} (onnx2tf 2.6.9, AI Edge Quantizer 0.5.1, LiteRT)", None, None)
old = pb.build; pb.build = lambda a: pb.bm._INT8TFLiteAdapter(path(*a.split("_v2_"))) if "_v2_" in a else old(a)
if sys.argv[1] == "analyze":
    out = {}
    for m in MODELS:
        b = {v: os.path.join(pb.DET_DIR, f"{m}_v2_{v}.boot.npz") for v in ("fp32", "dyn", "static", "mmfp")}; b = {v: np.load(p) for v, p in b.items() if os.path.exists(p)}
        if "fp32" not in b: continue
        out[m] = dict(fp32=round(float(b["fp32"]["point"]), 6))
        for v in ("dyn", "static", "mmfp"):
            if v not in b: continue
            d = b["fp32"]["boots"] - b[v]["boots"]; lo, hi = np.percentile(d, pb.CI); out[m][v] = dict(map=round(float(b[v]["point"]), 6), loss=round(float(b["fp32"]["point"] - b[v]["point"]), 6), ci=[round(lo, 6), round(hi, 6)])
        print(m, out[m])
    json.dump(out, open(os.path.join(pb.THESIS, "stages_experiments", "revision", "new_exports_map.json"), "w"), indent=2)
else:
    for a in sys.argv[1:]:
        m, v = a.split(":"); print(a, path(m, v), flush=True); pb.infer(f"{m}_v2_{v}"); pb.boot(f"{m}_v2_{v}")
