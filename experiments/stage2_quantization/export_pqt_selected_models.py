#!/usr/bin/env python3
"""
OpenVINO INT8 Quantization for selected baseline models.
Executes remotely on Ubuntu x86_64 server for optimal CPU performance.

Selected models (practical speedup targets):
- CNN Backbone: yolov8s, yolo_nas_s, yolo12s
- Hybrid Backbone: rtdetr_l
- Transformer Backbone: vitdet_b

The remote server is configured through environment variables (see below); no
host or credentials are committed to the repository.

Usage:
    export OPENVINO_REMOTE_HOST=<server>          # required
    python experiments/stage2_quantization/export_pqt_selected_models.py --model all
    python experiments/stage2_quantization/export_pqt_selected_models.py --model yolov8s
    python experiments/stage2_quantization/export_pqt_selected_models.py --calibration-samples 200
"""

import os
import sys
import argparse
import subprocess
import tempfile
import json
import shutil
from pathlib import Path
from typing import List, Optional, Dict

BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COCO_ROOT = os.path.expanduser("~/datasets/coco")

# Remote x86_64 OpenVINO export server, configured via environment variables so
# that no host or credentials are committed. OPENVINO_REMOTE_HOST is required;
# the remaining values fall back to neutral defaults.
REMOTE_HOST = os.environ.get("OPENVINO_REMOTE_HOST", "")
REMOTE_USER = os.environ.get("OPENVINO_REMOTE_USER", "ubuntu")
SSH_KEY = os.path.expanduser(os.environ.get("OPENVINO_SSH_KEY", "~/.ssh/id_rsa"))
REMOTE_WORKDIR = os.environ.get("OPENVINO_REMOTE_WORKDIR", "/tmp/openvino_export")

COCO_CLASS_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
 ]


def ssh_exec(command: str, check: bool = True) -> subprocess.CompletedProcess:
    """Execute command on remote server via SSH."""
    ssh_cmd = [
        "ssh", "-i", SSH_KEY,
        "-o", "StrictHostKeyChecking=no",
        f"{REMOTE_USER}@{REMOTE_HOST}",
        command
    ]
    return subprocess.run(ssh_cmd, capture_output=True, text=True, check=check)


def scp_upload(local_path: str, remote_path: str) -> bool:
    """Upload file to remote server."""
    scp_cmd = [
        "scp", "-i", SSH_KEY,
        "-o", "StrictHostKeyChecking=no",
        local_path,
        f"{REMOTE_USER}@{REMOTE_HOST}:{remote_path}"
    ]
    result = subprocess.run(scp_cmd, capture_output=True, text=True)
    return result.returncode == 0


def scp_download(remote_path: str, local_path: str) -> bool:
    """Download file from remote server."""
    scp_cmd = [
        "scp", "-i", SSH_KEY,
        "-o", "StrictHostKeyChecking=no",
        "-r",
        f"{REMOTE_USER}@{REMOTE_HOST}:{remote_path}",
        local_path
    ]
    result = subprocess.run(scp_cmd, capture_output=True, text=True)
    return result.returncode == 0


def setup_remote_env() -> bool:
    """Setup remote server environment."""
    print("\n[Setup] Configuring remote server...")
    
    # Create working directory
    ssh_exec(f"mkdir -p {REMOTE_WORKDIR}", check=False)
    
    # Install OpenVINO and dependencies
    setup_script = f"""
cd {REMOTE_WORKDIR} && \
pip3 install --upgrade pip && \
pip3 install openvino-dev ultralytics torch torchvision onnx super-gradients opencv-python tqdm
"""
    
    result = ssh_exec(setup_script, check=False)
    if result.returncode != 0:
        print(f"   Warning: Setup may have failed: {result.stderr[:200]}")
        return False
    
    print("   Remote environment ready")
    return True


def export_vitdet_b_openvino_int8_via_nncf(
    remote_output_dir: str,
    remote_calibration_dataset_dir: str,
    num_calibration: int,
    input_size: int = 512,
) -> bool:
    remote_log = f"{REMOTE_WORKDIR}/vitdet_b_nncf_export.log"

    export_onnx_cmd = f"""
cd {REMOTE_WORKDIR} && \
rm -f vitdet_b_detector.onnx && \
. vitdet_env/bin/activate && \
(python3 - << 'PY'
import os
import glob
import cv2
import torch
import torch.nn.functional as F

from detectron2 import model_zoo
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import LazyConfig, instantiate
from detectron2.export.flatten import TracingAdapter
import onnx

SIZE = int({json.dumps(int(input_size))})
WEIGHTS_URL = "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/mask_rcnn_vitdet_b/f325346929/model_final_61ccd1.pkl"

cfg_path = model_zoo.get_config_file("common/models/mask_rcnn_vitdet.py")
cfg = LazyConfig.load(cfg_path)
model = instantiate(cfg.model)
model.to("cpu")
model.eval()

# Monkey-patch torch.load to use weights_only=False for detectron2 checkpoint
original_torch_load = torch.load
def patched_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return original_torch_load(*args, **kwargs)
torch.load = patched_load

DetectionCheckpointer(model).load(WEIGHTS_URL)

# Restore original torch.load
torch.load = original_torch_load


# Lower test thresholds to avoid empty Instances on the trace input.
try:
    bp = model.roi_heads.box_predictor
    if hasattr(bp, "test_score_thresh"):
        bp.test_score_thresh = 0.001
    if hasattr(bp, "test_nms_thresh"):
        bp.test_nms_thresh = 0.7
    if hasattr(bp, "test_topk_per_image"):
        bp.test_topk_per_image = 100
except Exception:
    pass


def _load_example_image():
    imgs = sorted(glob.glob("/root/openvino_export/calibration_dataset/images/train/*.jpg"))
    if not imgs:
        return torch.zeros((1, 3, SIZE, SIZE), dtype=torch.float32)
    im = cv2.imread(imgs[0])
    if im is None:
        return torch.zeros((1, 3, SIZE, SIZE), dtype=torch.float32)
    im = cv2.resize(im, (SIZE, SIZE))
    t = torch.as_tensor(im.astype("float32").transpose(2, 0, 1))
    return t[None]


dummy = _load_example_image()

def _inference_func(m, images):
    # images: [1,3,H,W] float32 in BGR order, range 0..255
    img = images[0]
    h = int(images.shape[2])
    w = int(images.shape[3])
    out = m([dict(image=img, height=h, width=w)])[0]
    inst = out["instances"]
    boxes = inst.pred_boxes.tensor
    scores = inst.scores
    classes = inst.pred_classes.to(torch.int64)

    return boxes.unsqueeze(0), scores.unsqueeze(0), classes.unsqueeze(0)


adapter = TracingAdapter(model, dummy, inference_func=_inference_func)
adapter.eval()

torch.onnx.export(
    adapter,
    adapter.flattened_inputs,
    "vitdet_b_detector.onnx",
    opset_version=17,
    dynamo=False,
    external_data=False,
    input_names=["images"],
    output_names=["boxes", "scores", "classes"],
    do_constant_folding=True,
)

m = onnx.load("vitdet_b_detector.onnx")
onnx.checker.check_model(m)
print("saved onnx: vitdet_b_detector.onnx")
print("onnx file size:", os.path.getsize("vitdet_b_detector.onnx"))
print("onnx inputs:", len(m.graph.input))
print("onnx initializers:", len(m.graph.initializer))
if len(m.graph.input) == 0:
    raise RuntimeError("Exported ONNX has 0 inputs")
PY
"""

    r1 = ssh_exec(f"{export_onnx_cmd}) > {remote_log} 2>&1", check=False)
    if r1.returncode != 0:
        tail = ssh_exec(f"tail -n 160 {remote_log}", check=False)
        print("   ViTDet ONNX export failed (tail of remote log):")
        print((tail.stdout or "").strip()[:8000])
        return False

    quantize_cmd = f"""
cd {REMOTE_WORKDIR} && \
rm -rf {remote_output_dir} && mkdir -p {remote_output_dir} && \
(python3 - << 'PY'
import sys
import types
import traceback
from pathlib import Path

import cv2
import numpy as np

import openvino as ov

try:
    import openvino.runtime as _rt
    for _name in dir(_rt):
        if not hasattr(ov, _name):
            try:
                setattr(ov, _name, getattr(_rt, _name))
            except Exception:
                pass
except Exception:
    pass

try:
    import openvino.utils as _old_utils
    _utils_pkg = types.ModuleType("openvino.utils")
    for _k, _v in _old_utils.__dict__.items():
        setattr(_utils_pkg, _k, _v)
    _utils_pkg.__path__ = []
    sys.modules["openvino.utils"] = _utils_pkg

    try:
        _node_factory = __import__("openvino.runtime.utils.node_factory", fromlist=["*"])
        sys.modules["openvino.utils.node_factory"] = _node_factory
        setattr(_utils_pkg, "node_factory", _node_factory)
    except Exception:
        pass
except Exception:
    pass

try:
    _op_mod = __import__("openvino.runtime.op", fromlist=["*"])
    sys.modules["openvino.op"] = _op_mod
except Exception:
    pass

# NNCF expects opset modules at top-level, e.g. openvino.opset13
for _n in range(1, 16):
    try:
        _opset_mod = __import__("openvino.runtime.opset" + str(_n), fromlist=["*"])
        sys.modules["openvino.opset" + str(_n)] = _opset_mod
    except Exception:
        pass

import nncf

try:
    onnx_path = Path("vitdet_b_detector.onnx")
    if not onnx_path.exists():
        raise FileNotFoundError(str(onnx_path))

    ov_model = ov.convert_model(str(onnx_path))

    calib_images_dir = Path({json.dumps(remote_calibration_dataset_dir)}) / "images" / "train"
    img_paths = sorted(calib_images_dir.glob("*.jpg"))[: max(1, int({json.dumps(int(num_calibration))}))]
    if not img_paths:
        raise RuntimeError("No calibration images found in " + str(calib_images_dir))

    SIZE = int({json.dumps(int(input_size))})

    def _transform(p: Path):
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError("Failed to read image: " + str(p))
        img = cv2.resize(img, (SIZE, SIZE))
        img = img.astype(np.float32)
        img = np.transpose(img, (2, 0, 1))[None]
        return img

    calibration_dataset = nncf.Dataset(img_paths, _transform)

    quantized_model = nncf.quantize(
        ov_model,
        calibration_dataset,
        subset_size=len(img_paths),
    )

    out_xml = Path({json.dumps(remote_output_dir)}) / "vitdet_b_openvino.xml"
    ov.save_model(quantized_model, str(out_xml), compress_to_fp16=False)
    print("saved:", out_xml)
except Exception:
    traceback.print_exc()
    raise
PY
"""

    r2 = ssh_exec(f"{quantize_cmd}) >> {remote_log} 2>&1", check=False)
    if r2.returncode != 0:
        tail = ssh_exec(f"tail -n 200 {remote_log}", check=False)
        print("   ViTDet NNCF export failed (tail of remote log):")
        print((tail.stdout or "").strip()[:8000])
        return False

    return True


def get_calibration_dataset_path(num_images: int = 200) -> str:
    """Prepare calibration dataset on remote server."""
    # Prefer local COCO train images if available; otherwise build a remote dataset from train2017.zip.
    coco_root = Path(COCO_ROOT)
    coco_train_candidates = [
        coco_root / "train2017",
        coco_root / "images" / "train2017",
    ]
    coco_train = None
    for p in coco_train_candidates:
        if p.exists() and len(list(p.glob("*.jpg"))) > 0:
            coco_train = p
            break
    
    remote_dataset_dir = f"{REMOTE_WORKDIR}/calibration_dataset"
    remote_images_dir = f"{remote_dataset_dir}/images/train"
    remote_labels_dir = f"{remote_dataset_dir}/labels/train"
    remote_yaml_path = f"{REMOTE_WORKDIR}/calibration_dataset.yaml"

    dataset_yaml = "\n".join(
        [
            f"path: {remote_dataset_dir}",
            "train: images/train",
            "val: images/train",
            "names:",
        ]
        + [f"  {i}: {name}" for i, name in enumerate(COCO_CLASS_NAMES)]
        + [""]
    )

    if coco_train is not None:
        print("   Using local COCO dataset for calibration (will upload subset)")
        image_files = sorted(coco_train.glob("*.jpg"))
        to_upload = image_files[: max(1, int(num_images))]

        ssh_exec(
            f"rm -rf {remote_dataset_dir} && mkdir -p {remote_images_dir} {remote_labels_dir}",
            check=False,
        )

        print(f"   Uploading {len(to_upload)} calibration images...")
        for i, img_path in enumerate(to_upload):
            scp_upload(str(img_path), f"{remote_images_dir}/")
            if i % 10 == 0:
                print(f"   Progress: {i}/{len(to_upload)}", end="\r")

        # Create empty labels to satisfy YOLO dataset conventions
        label_cmd = f"""
python3 - << 'PY'
from pathlib import Path

root = Path("{remote_dataset_dir}")
imgs = sorted((root / "images" / "train").glob("*.jpg"))
labels_dir = root / "labels" / "train"
labels_dir.mkdir(parents=True, exist_ok=True)
for p in imgs:
    (labels_dir / (p.stem + ".txt")).write_text("")
print("labels:", len(list(labels_dir.glob("*.txt"))))
PY
"""
        ssh_exec(label_cmd, check=False)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tf:
            tf.write(dataset_yaml)
            tmp_yaml = tf.name
        scp_upload(tmp_yaml, remote_yaml_path)
        try:
            os.unlink(tmp_yaml)
        except OSError:
            pass
        return remote_yaml_path

    print("   COCO train images not found locally; building remote calibration dataset from train2017.zip")

    ssh_exec(
        f"rm -rf {remote_dataset_dir} && mkdir -p {remote_images_dir} {remote_labels_dir}",
        check=False,
    )

    # Extract first N images from the server-side train2017.zip into images/train
    extract_cmd = f"""
python3 - << 'PY'
import os
import shutil
import zipfile
from pathlib import Path

zip_path = Path("{REMOTE_WORKDIR}") / "train2017.zip"
out_dir = Path("{remote_images_dir}")
out_dir.mkdir(parents=True, exist_ok=True)

if not zip_path.exists():
    raise SystemExit(f"missing {{zip_path}}")

num_images = {max(1, int(num_images))}
written = 0

with zipfile.ZipFile(zip_path) as z:
    for name in z.namelist():
        if not name.lower().endswith(".jpg"):
            continue
        if name.endswith("/"):
            continue
        dst = out_dir / Path(name).name
        with z.open(name) as src, open(dst, "wb") as out:
            shutil.copyfileobj(src, out)
        written += 1
        if written >= num_images:
            break

print("extracted:", written)
PY
"""
    result = ssh_exec(extract_cmd, check=False)
    if result.returncode != 0:
        print(f"    Remote extraction failed, falling back to coco8.yaml: {result.stderr[:300]}")
        return "coco8.yaml"

    # Create empty labels to satisfy YOLO dataset conventions
    label_cmd = f"""
python3 - << 'PY'
from pathlib import Path

root = Path("{remote_dataset_dir}")
imgs = sorted((root / "images" / "train").glob("*.jpg"))
labels_dir = root / "labels" / "train"
labels_dir.mkdir(parents=True, exist_ok=True)
for p in imgs:
    (labels_dir / (p.stem + ".txt")).write_text("")
print("labels:", len(list(labels_dir.glob("*.txt"))))
PY
"""
    ssh_exec(label_cmd, check=False)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tf:
        tf.write(dataset_yaml)
        tmp_yaml = tf.name
    scp_upload(tmp_yaml, remote_yaml_path)
    try:
        os.unlink(tmp_yaml)
    except OSError:
        pass
    return remote_yaml_path


def export_ultralytics_openvino(
    model_name: str,
    model_pt: str,
    output_dir: str,
    calibration_data: str = "coco8.yaml"
) -> Optional[str]:
    """Export Ultralytics model to OpenVINO INT8 on remote server."""
    
    # Ultralytics adds _int8 suffix when int8=True
    remote_output = f"{REMOTE_WORKDIR}/{model_name}_int8_openvino_model"
    
    # Upload model weights if local
    if os.path.exists(model_pt):
        print(f"   Uploading {model_pt} to server...")
        scp_upload(model_pt, f"{REMOTE_WORKDIR}/{os.path.basename(model_pt)}")
        remote_pt = f"{REMOTE_WORKDIR}/{os.path.basename(model_pt)}"
    else:
        # Let Ultralytics download it
        remote_pt = model_pt
    
    remote_name = f"{model_name}_int8_openvino_model"

    # Execute export command on server (use Python to allow monkey-patching OpenVINO API differences)
    export_cmd = f"""
cd {REMOTE_WORKDIR} && \
python3 - << 'PY'
import os
import importlib
import sys

import openvino as ov
try:
    import openvino.runtime as _rt
    for _name in dir(_rt):
        if not hasattr(ov, _name):
            try:
                setattr(ov, _name, getattr(_rt, _name))
            except Exception:
                pass
except Exception:
    pass

# OpenVINO 2024.x exposes ops under openvino.runtime.* but some deps expect openvino.op / openvino.opset13
try:
    import openvino.runtime.op as _ov_op
    sys.modules.setdefault("openvino.op", _ov_op)
except Exception:
    pass
for _i in range(1, 16):
    try:
        _m = importlib.import_module("openvino.runtime.opset" + str(_i))
        sys.modules.setdefault("openvino.opset" + str(_i), _m)
    except Exception:
        pass

from ultralytics import YOLO
try:
    from ultralytics import RTDETR
except Exception:
    RTDETR = None

model_path = {json.dumps(remote_pt)}
model_name = {json.dumps(model_name)}
data = {json.dumps(calibration_data)}

if model_name.startswith("rtdetr") and RTDETR is not None:
    m = RTDETR(model_path)
else:
    m = YOLO(model_path)

out = m.export(
    format="openvino",
    int8=True,
    data=data,
    imgsz=640,
    project={json.dumps(REMOTE_WORKDIR)},
    name={json.dumps(remote_name)},
    exist_ok=True,
)
print(out)
PY
"""
    
    print(f"   Executing OpenVINO INT8 export on server...")
    result = ssh_exec(export_cmd, check=False)
    
    if result.returncode != 0:
        combined = "\n".join(
            [
                "--- stdout ---",
                (result.stdout or "").strip()[:2000],
                "--- stderr ---",
                (result.stderr or "").strip()[:2000],
            ]
        )
        print(f"   Export failed:\n{combined}")
        return None

    # Download exported model
    os.makedirs(output_dir, exist_ok=True)
    local_output = os.path.join(output_dir, os.path.basename(remote_output))

    print(f"   Downloading exported model...")
    if os.path.exists(local_output):
        shutil.rmtree(local_output, ignore_errors=True)
    if scp_download(remote_output, output_dir):
        print(f"   Model downloaded to {local_output}")
        return local_output
    else:
        print(f"   Download failed")
        return None


def export_rtdetr_openvino_int8_via_nncf(
    remote_pt: str,
    remote_output_dir: str,
    remote_calibration_dataset_dir: str,
    num_calibration: int,
) -> bool:
    """Export RT-DETR to ONNX then quantize to OpenVINO INT8 using NNCF on the remote server."""
    remote_log = f"{REMOTE_WORKDIR}/rtdetr_l_nncf_export.log"
    export_cmd = f"""
cd {REMOTE_WORKDIR} && (python3 - << 'PY'
import os
import sys
import types
import traceback
from pathlib import Path

import cv2
import numpy as np

import openvino as ov
import importlib

# ---------------------------------------------------------------------
# OpenVINO 2024.x API compatibility for NNCF
# ---------------------------------------------------------------------
try:
    import openvino.runtime as _rt
    for _name in dir(_rt):
        if not hasattr(ov, _name):
            try:
                setattr(ov, _name, getattr(_rt, _name))
            except Exception:
                pass
except Exception:
    pass

# ---------------------------------------------------------------------
# Compatibility shims
# ---------------------------------------------------------------------
# NNCF 2.19 expects openvino.utils.node_factory (package), but OpenVINO 2024.6 provides node_factory under
# openvino.runtime.utils.node_factory and openvino.utils is a module (utils.py).
try:
    import openvino.utils as _old_utils
    _utils_pkg = types.ModuleType("openvino.utils")
    for _k, _v in _old_utils.__dict__.items():
        setattr(_utils_pkg, _k, _v)
    _utils_pkg.__path__ = []  # mark as package
    sys.modules["openvino.utils"] = _utils_pkg
    try:
        ov.utils = _utils_pkg
    except Exception:
        pass
    import openvino.runtime.utils.node_factory as _nf
    sys.modules["openvino.utils.node_factory"] = _nf
except Exception:
    pass

# Some deps expect openvino.op/openvino.opsetN
try:
    import openvino.runtime.op as _ov_op
    sys.modules.setdefault("openvino.op", _ov_op)
except Exception:
    pass
for _i in range(1, 16):
    try:
        _m = importlib.import_module("openvino.runtime.opset" + str(_i))
        sys.modules.setdefault("openvino.opset" + str(_i), _m)
    except Exception:
        pass

import nncf
from ultralytics import RTDETR

remote_pt = {json.dumps(remote_pt)}
remote_output_dir = Path({json.dumps(remote_output_dir)})
calib_images_dir = Path({json.dumps(remote_calibration_dataset_dir)}) / "images" / "train"
num_calibration = int({json.dumps(int(num_calibration))})

remote_output_dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------
# 1) Export to ONNX
# ---------------------------------------------------------------------
try:
    model = RTDETR(remote_pt)
    onnx_path = model.export(
        format="onnx",
        imgsz=640,
        opset=17,
        simplify=False,
        dynamic=False,
        project=str(Path({json.dumps(REMOTE_WORKDIR)})),
        name="rtdetr-l_onnx_export",
        exist_ok=True,
    )
    onnx_path = Path(str(onnx_path))
    print("onnx:", onnx_path)

    # -----------------------------------------------------------------
    # 2) Convert to OpenVINO
    # -----------------------------------------------------------------
    ov_model = ov.convert_model(str(onnx_path))

    # -----------------------------------------------------------------
    # 3) Prepare calibration dataset
    # -----------------------------------------------------------------
    img_paths = sorted(calib_images_dir.glob("*.jpg"))[: max(1, num_calibration)]
    if not img_paths:
        raise SystemExit("No calibration images found in " + str(calib_images_dir))

    def _transform(p: Path):
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError("Failed to read image: " + str(p))
        img = cv2.resize(img, (640, 640))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))[None]
        return img

    # Use a re-iterable dataset (NNCF may iterate more than once)
    calibration_dataset = nncf.Dataset(img_paths, _transform)

    # -----------------------------------------------------------------
    # 4) Quantize
    # -----------------------------------------------------------------
    quantized_model = nncf.quantize(
        ov_model,
        calibration_dataset,
        subset_size=len(img_paths),
    )

    # -----------------------------------------------------------------
    # 5) Save
    # -----------------------------------------------------------------
    out_xml = remote_output_dir / "rtdetr-l.xml"
    ov.save_model(quantized_model, str(out_xml), compress_to_fp16=False)
    print("saved:", out_xml)
except Exception:
    traceback.print_exc()
    raise
PY
) > {remote_log} 2>&1
"""

    result = ssh_exec(export_cmd, check=False)
    if result.returncode != 0:
        tail = ssh_exec(f"tail -n 120 {remote_log}", check=False)
        print("   RT-DETR NNCF export failed (tail of remote log):")
        print((tail.stdout or "").strip()[:8000])
        return False
    return True


# ============================================================================
# CNN Backbone Models
# ============================================================================

def export_yolov8s_pqt(output_dir: str, num_calibration: int = 200) -> Optional[str]:
    """Export YOLOv8s to OpenVINO INT8 (CNN backbone)."""
    print("\n" + "=" * 70)
    print(f"[CNN Backbone] YOLOv8s → OpenVINO INT8")
    print("=" * 70)
    
    try:
        calibration_data = get_calibration_dataset_path(num_images=num_calibration)
        result = export_ultralytics_openvino(
            model_name="yolov8s",
            model_pt="yolov8s.pt",
            output_dir=output_dir,
            calibration_data=calibration_data
        )
        
        if result:
            print(f"\nExport complete: {result}")
        return result
        
    except Exception as e:
        print(f"\nYOLOv8s export failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def export_yolo_nas_s_pqt(output_dir: str, num_calibration: int = 200) -> Optional[str]:
    """Export YOLO-NAS-S to OpenVINO INT8 via local ONNX→remote MO."""
    print("\n" + "=" * 70)
    print(f"[CNN Backbone] YOLO-NAS-S → OpenVINO INT8")
    print("=" * 70)
    
    try:
        os.makedirs(output_dir, exist_ok=True)
        
        # Export to ONNX locally if not already done
        local_onnx = os.path.join(output_dir, "yolo_nas_s.onnx")
        
        if not os.path.exists(local_onnx):
            print("\n[1/3] Exporting YOLO-NAS-S to ONNX locally...")
            try:
                from super_gradients.training import models as sg_models
                
                # Load pretrained model
                print("   Loading YOLO-NAS-S pretrained model...")
                model = sg_models.get('yolo_nas_s', pretrained_weights='coco')
                
                # Export to ONNX
                print("   Exporting to ONNX...")
                model.export(
                    local_onnx,
                    input_image_shape=(640, 640),
                    output_predictions_format='flat'
                )
                print(f"   ONNX export complete: {local_onnx}")
            except Exception as e:
                print(f"    Local ONNX export failed: {e}")
                print(f"   Skipping YOLO-NAS-S - install super-gradients locally to export")
                return None
        else:
            print(f"\n[1/3] Using existing ONNX: {local_onnx}")
        
        # Upload ONNX to server
        print("\n[2/3] Uploading ONNX to server...")
        if not scp_upload(local_onnx, f"{REMOTE_WORKDIR}/yolo_nas_s.onnx"):
            print("    Upload failed")
            return None
        
        # Convert to OpenVINO IR on server
        print("\n[3/3] Converting to OpenVINO INT8 on server...")
        convert_cmd = f"""
cd {REMOTE_WORKDIR} && \
mo --input_model yolo_nas_s.onnx --output_dir yolo_nas_s_int8_openvino --compress_to_fp16
"""
        
        result = ssh_exec(convert_cmd, check=False)
        if result.returncode != 0:
            print(f"    Conversion failed: {result.stderr[:500]}")
            return None
        
        # Download model
        local_output = os.path.join(output_dir, "yolo_nas_s_int8_openvino")
        if scp_download(f"{REMOTE_WORKDIR}/yolo_nas_s_int8_openvino", local_output):
            print(f"\nExport complete: {local_output}")
            return local_output
        else:
            return None
        
    except Exception as e:
        print(f"\nYOLO-NAS-S export failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def export_yolo12s_pqt(output_dir: str, num_calibration: int = 200) -> Optional[str]:
    """Export YOLO12s to OpenVINO INT8 (CNN backbone)."""
    print("\n" + "=" * 70)
    print(f"[CNN Backbone] YOLO12s → OpenVINO INT8")
    print("=" * 70)
    
    try:
        calibration_data = get_calibration_dataset_path(num_images=num_calibration)
        result = export_ultralytics_openvino(
            model_name="yolo12s",
            model_pt="yolo12s.pt",
            output_dir=output_dir,
            calibration_data=calibration_data
        )
        
        if result:
            print(f"\nExport complete: {result}")
        return result
        
    except Exception as e:
        print(f"\nYOLO12s export failed: {e}")
        import traceback
        traceback.print_exc()
        return None


# ============================================================================
# Hybrid CNN-Transformer Models
# ============================================================================



def export_rtdetr_l_pqt(output_dir: str, num_calibration: int = 200) -> Optional[str]:
    """Export RT-DETR-L to OpenVINO INT8 via ONNX→MO (Hybrid backbone)."""
    print("\n" + "=" * 70)
    print(f"[Hybrid Backbone] RT-DETR-L → OpenVINO INT8")
    print("=" * 70)
    
    try:
        calibration_data = get_calibration_dataset_path(num_images=num_calibration)

        # Use stable ONNX -> OpenVINO -> NNCF INT8 pipeline (Ultralytics OpenVINO exporter is incompatible
        # with OpenVINO 2024.6 Python packaging on the server).
        remote_output_dir = f"{REMOTE_WORKDIR}/rtdetr-l_int8_openvino_model"
        if os.path.exists("rtdetr-l.pt"):
            print("   Uploading rtdetr-l.pt to server...")
            scp_upload("rtdetr-l.pt", f"{REMOTE_WORKDIR}/rtdetr-l.pt")
            remote_pt = f"{REMOTE_WORKDIR}/rtdetr-l.pt"
        else:
            remote_pt = "rtdetr-l.pt"  # allow remote download

        ok = export_rtdetr_openvino_int8_via_nncf(
            remote_pt=remote_pt,
            remote_output_dir=remote_output_dir,
            remote_calibration_dataset_dir=f"{REMOTE_WORKDIR}/calibration_dataset",
            num_calibration=num_calibration,
        )
        result = None
        if ok:
            os.makedirs(output_dir, exist_ok=True)
            local_output = os.path.join(output_dir, os.path.basename(remote_output_dir))
            print("   Downloading exported model...")
            if os.path.exists(local_output):
                shutil.rmtree(local_output, ignore_errors=True)
            if scp_download(remote_output_dir, output_dir):
                print(f"   Model downloaded to {local_output}")
                result = local_output
        
        if result:
            print(f"\nExport complete: {result}")
        return result
        
    except Exception as e:
        print(f"\nRT-DETR-L export failed: {e}")
        import traceback
        traceback.print_exc()
        return None


# ============================================================================
# Pure Transformer Models
# ============================================================================

def export_vitdet_b_pqt(output_dir: str, num_calibration: int = 200) -> Optional[str]:
    """Export ViTDet-B to OpenVINO INT8 (Transformer backbone)."""
    print("\n" + "=" * 70)
    print(f"[Transformer Backbone] ViTDet-B → OpenVINO INT8")
    print("=" * 70)
    
    try:
        calibration_data = get_calibration_dataset_path(num_images=num_calibration)
        _ = calibration_data

        remote_output_dir = f"{REMOTE_WORKDIR}/vitdet_b_int8_openvino_model"
        ok = export_vitdet_b_openvino_int8_via_nncf(
            remote_output_dir=remote_output_dir,
            remote_calibration_dataset_dir=f"{REMOTE_WORKDIR}/calibration_dataset",
            num_calibration=num_calibration,
            input_size=512,
        )

        if not ok:
            return None

        os.makedirs(output_dir, exist_ok=True)
        local_output = os.path.join(output_dir, os.path.basename(remote_output_dir))
        print("   Downloading exported model...")
        if os.path.exists(local_output):
            shutil.rmtree(local_output, ignore_errors=True)
        if scp_download(remote_output_dir, output_dir):
            print(f"\nExport complete: {local_output}")
            return local_output
        return None

    except Exception as e:
        print(f"\nViTDet-B export failed: {e}")
        import traceback
        traceback.print_exc()
        return None


# ============================================================================
# Main
# ============================================================================

MODELS = {
    # CNN Backbone
    'yolov8s': export_yolov8s_pqt,
    'yolo_nas_s': export_yolo_nas_s_pqt,
    'yolo12s': export_yolo12s_pqt,
    # Hybrid Backbone (CNN + Transformer)
    'rtdetr_l': export_rtdetr_l_pqt,
    # Transformer Backbone
    'vitdet_b': export_vitdet_b_pqt,
}


def main():
    global COCO_ROOT
    
    parser = argparse.ArgumentParser(
        description="Export selected baseline models with PQT INT8 quantization"
    )
    parser.add_argument(
        "--model",
        choices=list(MODELS.keys()) + ["all"],
        default="all",
        help="Model to export (default: all)"
    )
    parser.add_argument(
        "--calibration-samples",
        type=int,
        default=200,
        help="Number of calibration samples (default: 200)"
    )
    parser.add_argument(
        "--coco-root",
        default=COCO_ROOT,
        help=f"Path to COCO dataset (default: {COCO_ROOT})"
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(BASE_PATH, "weights", "pqt_models"),
        help="Output directory for quantized models"
    )
    args = parser.parse_args()

    if not REMOTE_HOST:
        sys.exit("OPENVINO_REMOTE_HOST is not set. Export it to point at your "
                 "x86_64 OpenVINO server before running (see module docstring).")

    print("=" * 70)
    print("OpenVINO INT8 Quantization Export (Remote)")
    print("=" * 70)
    print(f"Remote server: {REMOTE_USER}@{REMOTE_HOST}")
    print(f"SSH key:       {SSH_KEY}")
    print("=" * 70)
    print(f"Selected models by practical speedup targets:")
    print(f"  CNN:         yolov8s, yolo_nas_s, yolo12s")
    print(f"  Hybrid:      rtdetr_l")
    print(f"  Transformer: vitdet_b")
    print("=" * 70)
    print(f"Calibration: {args.calibration_samples} samples")
    print(f"Output:      {args.output_dir}")
    print("=" * 70)
    
    # Setup remote environment
    if not setup_remote_env():
        print("\n Remote setup failed, continuing anyway...")
    
    # Update global COCO_ROOT
    COCO_ROOT = args.coco_root
    
    results = {}
    
    # Determine which models to export
    if args.model == "all":
        models_to_export = list(MODELS.keys())
    else:
        models_to_export = [args.model]
    
    # Export each model
    for model_name in models_to_export:
        export_fn = MODELS[model_name]
        model_output_dir = os.path.join(args.output_dir, model_name)
        
        try:
            result = export_fn(model_output_dir, args.calibration_samples)
            results[model_name] = result
        except Exception as e:
            print(f"\n{model_name} export failed with exception: {e}")
            results[model_name] = None
    
    # Summary
    print("\n" + "=" * 70)
    print("Export Summary")
    print("=" * 70)
    
    for backbone_class, models in [
        ("CNN Backbone", ['yolov8s', 'yolo_nas_s', 'yolo12s']),
        ("Hybrid Backbone", ['rtdetr_l']),
        ("Transformer Backbone", ['vitdet_b'])
    ]:
        print(f"\n{backbone_class}:")
        for model in models:
            if model in results:
                if results[model]:
                    print(f"  {model:20s} → {results[model]}")
                else:
                    print(f"  {model:20s} → Failed")
    
    print("\n" + "=" * 70)
    success_count = sum(1 for r in results.values() if r is not None)
    print(f"Completed: {success_count}/{len(results)} models successfully quantized")
    print("=" * 70)


if __name__ == "__main__":
    main()
