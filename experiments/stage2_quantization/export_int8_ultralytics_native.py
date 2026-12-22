#!/usr/bin/env python3
"""
Ultralytics-native INT8 TFLite export (OFFLINE / Mac-only).

Purpose:
  - Re-export YOLO12s INT8 with the CURRENTLY installed Ultralytics (>=8.3.202,
    which carries the per-channel INT8 / batchmatmul_unfold fix) to test whether
    the January "YOLO12s INT8 mAP=0" recovers.  [thesis Stage-2 extension (a)]
  - Reusable for yolov8s (control) and later yolo26n/yolo26s (extension b/e).

What Ultralytics produces (format='tflite', int8=True, data=<yaml>):
  a directory <model>_saved_model/ containing several tflite files. The two we
  care about:
    <model>_int8.tflite               -> DYNAMIC-RANGE (float32 I/O)   [matches old int8_models/*]
    <model>_full_integer_quant.tflite -> FULL-INTEGER  (int8 I/O)      [genuine INT8]
  We copy BOTH into int8_models/ under explicit, self-describing names and print
  the I/O dtype + quantization of each so the labelling can never drift again.

Calibration: real images via the Ultralytics `data=` yaml (default coco128.yaml,
128 real COCO images letterboxed at imgsz) — NOT random noise. This is the
correct PTQ calibration source (the old scripts/export_yolo_tflite.py used
np.random, a likely cause of accuracy loss).

Run (one model):
  ./venv_py311/bin/python scripts/export_int8_ultralytics_native.py --weights yolo12s.pt
  ./venv_py311/bin/python scripts/export_int8_ultralytics_native.py --weights yolov8s.pt
  # later, after upgrading ultralytics to a YOLO26 build:
  #   --weights yolo26s.pt   (see run-book RUNBOOK.md, YOLO26 section)

Outputs -> int8_models/<stem>_reexport_dynamic.tflite
           int8_models/<stem>_reexport_fullint8.tflite
Does NOT touch the existing int8_models/<m>_int8.tflite (the January artifacts).
"""
import argparse, os, shutil, sys, glob, datetime
from pathlib import Path

ROOT = "."
os.chdir(ROOT)


def log(*a):
    print(f"[{datetime.datetime.now():%H:%M:%S}]", *a, flush=True)


def tflite_io_info(path):
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=str(path)); it.allocate_tensors()
    i = it.get_input_details()[0]; o = it.get_output_details()[0]
    return (f"in dtype={i['dtype'].__name__} quant={i['quantization']} | "
            f"out shape={list(o['shape'])} dtype={o['dtype'].__name__} quant={o['quantization']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="e.g. yolo12s.pt, yolov8s.pt, yolo26s.pt")
    ap.add_argument("--data", default="coco128.yaml", help="calibration dataset yaml (real images)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--dest", default="int8_models")
    args = ap.parse_args()

    import ultralytics
    from ultralytics import YOLO
    log(f"ultralytics {ultralytics.__version__}  weights={args.weights}  data={args.data}  imgsz={args.imgsz}")

    stem = Path(args.weights).stem
    model = YOLO(args.weights)
    log("exporting INT8 TFLite (this runs .pt -> ONNX -> onnx2tf -> tflite; minutes)...")
    out = model.export(format="tflite", int8=True, data=args.data, imgsz=args.imgsz, verbose=True)
    sm_dir = Path(out).parent if str(out).endswith(".tflite") else Path(f"{stem}_saved_model")
    log(f"export returned: {out}  (saved_model dir: {sm_dir})")

    produced = sorted(glob.glob(str(sm_dir / "*.tflite")))
    log(f"tflite files produced: {[Path(p).name for p in produced]}")

    os.makedirs(args.dest, exist_ok=True)
    mapping = {
        f"{stem}_full_integer_quant.tflite": f"{stem}_reexport_fullint8.tflite",
        f"{stem}_int8.tflite":               f"{stem}_reexport_dynamic.tflite",
    }
    copied = []
    for src_name, dst_name in mapping.items():
        src = sm_dir / src_name
        if src.exists():
            dst = Path(args.dest) / dst_name
            shutil.copy2(src, dst); copied.append(dst)
            log(f"  copied {src_name} -> {dst}")
            try:
                log(f"    [{dst.name}] {tflite_io_info(dst)}")
            except Exception as e:
                log(f"    (introspection failed: {e})")
    if not copied:
        log("WARNING: expected full_integer_quant/int8 tflite not found; inspect saved_model dir manually.")
    log("DONE. Next: add the copied files to scripts/retest_int8_disambiguation.py CANDIDATES and re-eval.")


if __name__ == "__main__":
    main()
