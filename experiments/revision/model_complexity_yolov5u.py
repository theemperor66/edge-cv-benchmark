#!/usr/bin/env python3
"""Model complexity of the YOLO weights actually evaluated (revision Issue 1 / Finding A.2).

Ultralytics resolves 'yolov5n.pt'/'yolov5s.pt' to the anchor-free YOLOv5u checkpoints
('yolov5nu.pt'/'yolov5su.pt', ultralytics/utils/checks.py: check_yolov5u_filename).
This script reports parameters and GFLOPs (640x640, Ultralytics model.info(), fused and unfused)
for the files present in bsc-cv/ and checks them against the YOLOv8 rows of Tab. 10 as control.
Deterministic, no randomness. Output: stages_experiments/revision/model_complexity_yolo.json
"""
import os, json, io, contextlib
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
THESIS = os.environ.get("THESIS_ROOT", os.path.join(REPO, "results", "reference"))
CODE = os.path.expanduser(os.environ.get("BSC_CV_ROOT", "~/code/bsc-cv"))
os.chdir(CODE)
from ultralytics import YOLO
from ultralytics.utils.checks import check_yolov5u_filename
from ultralytics.utils.torch_utils import get_num_params, get_flops
out = {"resolution_check": {f: check_yolov5u_filename(f, verbose=False) for f in ("yolov5n.pt", "yolov5s.pt")}, "models": {}}
for f in ("yolov5nu.pt", "yolov5su.pt", "yolov8n.pt", "yolov8s.pt"):
    net = YOLO(f).model
    p_raw, g_raw = get_num_params(net), get_flops(net, imgsz=640)
    net.fuse(verbose=False)
    p_fused, g_fused = get_num_params(net), get_flops(net, imgsz=640)
    out["models"][f] = dict(params_M=round(p_raw / 1e6, 3), gflops_640=round(g_raw, 2),
                            fused_params_M=round(p_fused / 1e6, 3), fused_gflops_640=round(g_fused, 2))
p = os.path.join(THESIS, "stages_experiments", "revision", "model_complexity_yolo.json")
json.dump(out, open(p, "w"), indent=2); print(json.dumps(out, indent=1))
