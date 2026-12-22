#!/usr/bin/env python3
"""
Export YOLO-NAS S to TFLite INT8 using COCO train for calibration.

This script has two modes:
1. --step onnx: Export to ONNX (run with venv_py311 which has super_gradients)
2. --step tflite: Convert ONNX to TFLite INT8 (run with venv_export which has TensorFlow)

Usage:
    # Step 1: Export to ONNX
    venv_py311/bin/python scripts/export_yolo_nas_tflite_int8.py --step onnx
    
    # Step 2: Convert to TFLite INT8
    venv_export/bin/python scripts/export_yolo_nas_tflite_int8.py --step tflite
"""

import os
import sys
import ssl
import argparse
from pathlib import Path

# Disable SSL verification for model downloads
ssl._create_default_https_context = ssl._create_unverified_context

BASE_PATH = "."
OUTPUT_DIR = os.path.join(BASE_PATH, "weights", "yolo_nas_s_int8")
ONNX_PATH = os.path.join(OUTPUT_DIR, "yolo_nas_s.onnx")
IMGSZ = 640


def step_export_onnx():
    """
    Step 1: Export YOLO-NAS S to ONNX format using super_gradients.
    """
    import torch
    from super_gradients.training import models
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("=" * 60)
    print("YOLO-NAS S ONNX Export (Step 1)")
    print("=" * 60)
    
    local_weights = os.path.join(BASE_PATH, "yolo_nas_s.pt")
    
    print("\n[1/2] Loading YOLO-NAS S model...")
    print("  Downloading pretrained COCO weights from Deci...")
    model = models.get("yolo_nas_s", pretrained_weights="coco")
    
    model.eval()
    
    print("\n[2/2] Exporting to ONNX...")
    # Use model's built-in export method
    # preprocessing=False since we loaded weights without training params
    model.export(
        ONNX_PATH,
        input_image_shape=(IMGSZ, IMGSZ),
        output_predictions_format="FLAT_FORMAT",
        preprocessing=False
    )
    
    size_mb = os.path.getsize(ONNX_PATH) / (1024 * 1024)
    print(f"\nONNX export successful: {ONNX_PATH}")
    print(f"  Model size: {size_mb:.2f} MB")
    print("\nNext step: Run step 2 to convert to TFLite INT8")
    return ONNX_PATH


def get_coco_calibration_images(coco_root: str, num_samples: int = 200):
    """
    Load COCO train2017 images for calibration.
    """
    import cv2
    import numpy as np
    
    train_dir = Path(coco_root) / "train2017"
    
    if not train_dir.exists():
        print(f"Warning: COCO train2017 not found at {train_dir}")
        print("Using random calibration data...")
        for _ in range(num_samples):
            yield np.random.rand(1, IMGSZ, IMGSZ, 3).astype(np.float32)
        return
    
    image_files = sorted(train_dir.glob("*.jpg"))[:num_samples]
    print(f"Using {len(image_files)} COCO train images for calibration")
    
    for img_path in image_files:
        try:
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMGSZ, IMGSZ))
            img = img.astype(np.float32) / 255.0
            img = np.expand_dims(img, axis=0)
            yield img
        except Exception:
            yield np.random.rand(1, IMGSZ, IMGSZ, 3).astype(np.float32)


def step_convert_tflite(coco_root: str, num_calibration_samples: int = 200):
    """
    Step 2: Convert ONNX to TFLite INT8 using COCO train for calibration.
    Run this with venv_export.
    """
    import tensorflow as tf
    import numpy as np
    
    print("=" * 60)
    print("YOLO-NAS S TFLite INT8 Conversion (Step 2)")
    print("=" * 60)
    
    if not os.path.exists(ONNX_PATH):
        print(f"ERROR: ONNX file not found: {ONNX_PATH}")
        print("Run step 1 first: venv_py311/bin/python scripts/export_yolo_nas_tflite_int8.py --step onnx")
        return None
    
    saved_model_dir = os.path.join(OUTPUT_DIR, "saved_model")
    
    print("\n[1/3] Converting ONNX to TensorFlow SavedModel...")
    os.system(f"onnx2tf -i {ONNX_PATH} -o {saved_model_dir} -osd")
    
    if not os.path.exists(saved_model_dir):
        print(f"ERROR: SavedModel conversion failed")
        return None
    
    print("\n[2/3] Creating representative dataset from COCO train...")
    
    def representative_dataset_gen():
        for img in get_coco_calibration_images(coco_root, num_calibration_samples):
            yield [img]
    
    print("\n[3/3] Quantizing to TFLite INT8...")
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset_gen
    
    # Try full INT8 first
    try:
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        tflite_model = converter.convert()
    except Exception as e:
        print(f"Full INT8 failed: {e}")
        print("Trying hybrid quantization...")
        converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset_gen
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
            tf.lite.OpsSet.TFLITE_BUILTINS
        ]
        tflite_model = converter.convert()
    
    tflite_path = os.path.join(OUTPUT_DIR, "yolo_nas_s_int8.tflite")
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    
    size_mb = len(tflite_model) / (1024 * 1024)
    print(f"\nTFLite INT8 export successful: {tflite_path}")
    print(f"  Model size: {size_mb:.2f} MB")
    return tflite_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export YOLO-NAS S to TFLite INT8")
    parser.add_argument("--step", choices=["onnx", "tflite", "all"], default="all",
                        help="Which step to run: onnx, tflite, or all")
    parser.add_argument("--coco-root", default=os.path.expanduser("~/datasets/coco"),
                        help="Path to COCO dataset root")
    parser.add_argument("--num-samples", type=int, default=200,
                        help="Number of calibration samples")
    args = parser.parse_args()
    
    # Check for alternative COCO locations
    alt_paths = [
        os.path.join(BASE_PATH, "data", "coco"),
        "/datasets/coco",
        os.path.expanduser("~/data/coco")
    ]
    for alt in alt_paths:
        if os.path.exists(os.path.join(alt, "train2017")):
            args.coco_root = alt
            break
    
    try:
        if args.step == "onnx" or args.step == "all":
            step_export_onnx()
        
        if args.step == "tflite" or args.step == "all":
            step_convert_tflite(args.coco_root, args.num_samples)
            
        print("\nExport complete!")
    except Exception as e:
        print(f"\nExport failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
