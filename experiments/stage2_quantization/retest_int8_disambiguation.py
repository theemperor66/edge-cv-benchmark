#!/usr/bin/env python3
"""
INT8 disambiguation re-test (OFFLINE / Mac-only; accuracy is hardware-independent).

Question this answers (thesis Stage-2 "YOLO12s INT8 mAP=0" mystery):
  The repo has TWO kinds of "int8" tflite per model:
    (A) int8_models/<m>_int8.tflite        -> DYNAMIC-RANGE (float32 I/O, int8 weights, float activations)
    (B) weights/pqt_models/<m>_pqt_int8.tflite -> GENUINE FULL-INTEGER (int8 I/O, scale 1/255 zp -128)
  We do not yet know which produced the thesis numbers, nor whether the YOLO12s
  mAP=0 is a quantization collapse (full-int8) or a decode/postproc artifact
  (dynamic-range). Evaluate BOTH for yolo12s, with yolov8s as the control
  (thesis: int8 mAP 0.408).

Faithful to the thesis Stage-2 harness: reuses evaluate_model + COCODataset from
scripts/benchmark_tflite_int8_conf025.py UNCHANGED (conf=0.25, iou=0.6, threads=4,
seed-42 random 2000-image subset, pycocotools COCOeval, COCO80->91 remap).

Run:  ./venv_py311/bin/python scripts/retest_int8_disambiguation.py
Out:  results/int8_disambiguation.json
"""
import os, sys, json, importlib.util, datetime
from pathlib import Path

ROOT = "."
sys.path.insert(0, ROOT)
os.chdir(ROOT)

# load the canonical Stage-2 eval harness by file path (ai_edge_litert only; no TF)
_spec = importlib.util.spec_from_file_location(
    "conf025", os.path.join(ROOT, "scripts", "benchmark_tflite_int8_conf025.py"))
conf025 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(conf025)

LIMIT, SEED, CONF, IOU, THREADS = 2000, 42, 0.25, 0.6, 4

def log(*a): print(f"[{datetime.datetime.now():%H:%M:%S}]", *a, flush=True)

# (label, path, expectation note)
CANDIDATES = [
    ("yolo12s_int8_dynamic",   "int8_models/yolo12s_int8.tflite"),
    ("yolo12s_pqt_full_int8",  "weights/pqt_models/yolo12s_pqt_int8.tflite"),
    ("yolov8s_int8_dynamic",   "int8_models/yolov8s_int8.tflite"),
    ("yolov8s_pqt_full_int8",  "weights/pqt_models/yolov8s_pqt_int8.tflite"),
]

def main():
    log(f"loading COCO val2017 from datasets/coco_val ...")
    ds = conf025.COCODataset(root_path="datasets/coco_val")
    ds.load()
    import random
    random.seed(SEED)
    ds.samples = random.sample(ds.samples, LIMIT)
    log(f"subset: {len(ds.samples)} images (seed={SEED})")

    out = {"_config": dict(limit=LIMIT, seed=SEED, conf=CONF, iou=IOU, threads=THREADS,
                           ultralytics_note="files pre-built; see int8_reexport_8324 for fresh export",
                           timestamp=datetime.datetime.now().isoformat())}
    for label, path in CANDIDATES:
        log(f"=== {label}  ({path}) ===")
        if not Path(path).exists():
            log(f"  MISSING -> skip"); out[label] = {"error": "file not found", "path": path}; continue
        try:
            m = conf025.evaluate_model(
                Path(path), ds, label, input_size=(640, 640),
                conf_threshold=CONF, iou_threshold=IOU, num_threads=THREADS,
                float_input_range="0-1")
            m["path"] = path
            out[label] = m
            log(f"  mAP@[.5:.95]={m['map_50_95']:.4f}  mAP@.5={m['map_50']:.4f}  "
                f"P={m['precision']:.3f} R={m['recall']:.3f}")
        except Exception as e:
            import traceback; traceback.print_exc()
            out[label] = {"error": str(e), "path": path}
        # write incrementally so a slow/failed model never loses earlier results
        os.makedirs("results", exist_ok=True)
        json.dump(out, open("results/int8_disambiguation.json", "w"), indent=2)
    log("DONE -> results/int8_disambiguation.json")

if __name__ == "__main__":
    main()
