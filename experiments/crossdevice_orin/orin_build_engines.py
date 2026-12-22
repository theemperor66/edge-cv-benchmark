#!/usr/bin/env python3
"""
Build TensorRT engines (FP16 + INT8) for the thesis YOLO models on the Jetson Orin,
using ultralytics' exporter. INT8 calibration uses coco128 (speed/power of an INT8 engine
is set by precision+architecture, not calibration quality -- accuracy is a separate study).

Engines are written to ~/bench/engines/<model>_<precision>.engine .
Usage: orin_build_engines.py [model ...]   (default: yolov8s yolo26n yolo26s yolo12s)
"""
import os
import shutil
import sys
import time
from pathlib import Path

WEIGHTS = Path.home() / "bench" / "weights"
OUT = Path.home() / "bench" / "engines"
DATA = str(Path.home() / "bench" / "coco128.yaml")  # INT8 calibration set
IMGSZ = 640

DEFAULT_MODELS = ["yolov8s", "yolo26n", "yolo26s", "yolo12s"]


def build(model: str, precision: str) -> str:
    from ultralytics import YOLO

    dst = OUT / f"{model}_{precision}.engine"
    if dst.exists():
        print(f"[skip] {dst.name} already exists", flush=True)
        return "skip"
    pt = WEIGHTS / f"{model}.pt"
    if not pt.exists():
        print(f"[FAIL] missing weights {pt}", flush=True)
        return "fail"
    kw = dict(format="engine", imgsz=IMGSZ, device=0, verbose=False, workspace=None)
    if precision == "fp16":
        kw["half"] = True
    elif precision == "int8":
        kw["int8"] = True
        kw["data"] = DATA
    t0 = time.time()
    print(f"[build] {model} {precision} ...", flush=True)
    try:
        out = YOLO(str(pt)).export(**kw)
    except Exception as e:
        print(f"[FAIL] {model} {precision}: {e}", flush=True)
        return "fail"
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.move(str(out), str(dst))
    # ultralytics also drops a .onnx/.cache next to the .pt; leave them.
    print(f"[ok]   {dst.name}  ({time.time()-t0:.0f}s)", flush=True)
    return "ok"


def main():
    models = sys.argv[1:] or DEFAULT_MODELS
    precs = os.environ.get("PRECS", "fp32 fp16 int8").split()  # fp32 = default export (no half/int8)
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for m in models:
        for prec in precs:
            summary.append((m, prec, build(m, prec)))
    print("\n=== ENGINE BUILD SUMMARY ===")
    for m, prec, st in summary:
        print(f"  {m:10s} {prec:5s} {st}")
    print("ENGINES_DONE")


if __name__ == "__main__":
    main()
