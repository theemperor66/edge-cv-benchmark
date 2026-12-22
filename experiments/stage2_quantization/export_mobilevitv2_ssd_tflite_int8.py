#!/usr/bin/env python3
"""
Export MobileViTv2-SSD-0.5 to TFLite INT8 using COCO train for calibration.

Usage:
    python scripts/export_mobilevitv2_ssd_tflite_int8.py

Requirements:
    - cvnets (Apple's ML-CVNets)
    - torch, onnx, onnx2tf, tensorflow
    - COCO train2017 images for calibration
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Generator, List

import numpy as np
import torch
import cv2
from PIL import Image


def load_mobilevitv2_ssd(width_multiplier: float = 0.5):
    """
    Load MobileViTv2-SSD model from CVNets.
    """
    from cvnets import get_model, modeling_arguments
    from options.utils import load_config_file
    
    weights_dir = Path("weights/mobilevitv2_ssd")
    weights_path = weights_dir / f"coco-ssd-mobilevitv2-{width_multiplier}.pt"
    yaml_path = weights_dir / f"coco-ssd-mobilevitv2-{width_multiplier}.yaml"
    
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")
    if not yaml_path.exists():
        raise FileNotFoundError(f"Config not found: {yaml_path}")
    
    # Parse CVNets options
    parser = argparse.ArgumentParser()
    modeling_arguments(parser)
    opts = parser.parse_args([])
    setattr(opts, "common.config_file", str(yaml_path))
    opts = load_config_file(opts)
    
    # Set model parameters
    setattr(opts, "model.detection.n_classes", 81)  # 80 COCO + background
    setattr(opts, "model.classification.mitv2.width_multiplier", width_multiplier)
    
    # Build model
    model = get_model(opts, category="detection", model_name="ssd")
    
    # Load weights
    state_dict = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    
    print(f"Loaded MobileViTv2-SSD-{width_multiplier} from {weights_path}")
    return model, opts


def export_to_onnx(model, opts, output_path: str, imgsz: int = 320):
    """
    Export CVNets model to ONNX format.
    """
    print(f"Exporting to ONNX: {output_path}")
    
    # Create dummy input (NCHW format)
    dummy_input = torch.randn(1, 3, imgsz, imgsz)
    
    # Export to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        opset_version=13,
        input_names=['input'],
        output_names=['boxes', 'scores', 'labels'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'boxes': {0: 'batch_size'},
            'scores': {0: 'batch_size'},
            'labels': {0: 'batch_size'}
        },
        do_constant_folding=True
    )
    
    print(f"ONNX export successful: {output_path}")
    return output_path


def get_coco_calibration_images(
    coco_root: str,
    num_samples: int = 200,
    imgsz: int = 320
) -> Generator[np.ndarray, None, None]:
    """
    Load COCO train2017 images for calibration.
    
    Args:
        coco_root: Path to COCO dataset root (should contain train2017/)
        num_samples: Number of images to use for calibration
        imgsz: Target image size
    
    Yields:
        Preprocessed images as numpy arrays
    """
    train_dir = Path(coco_root) / "train2017"
    
    if not train_dir.exists():
        print(f"Warning: COCO train2017 not found at {train_dir}")
        print("Falling back to random calibration data...")
        for _ in range(num_samples):
            yield np.random.rand(1, imgsz, imgsz, 3).astype(np.float32)
        return
    
    # Get list of images
    image_files = sorted(train_dir.glob("*.jpg"))[:num_samples]
    print(f"Using {len(image_files)} COCO train images for calibration")
    
    for img_path in image_files:
        try:
            # Load and preprocess image
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (imgsz, imgsz))
            img = img.astype(np.float32) / 255.0
            img = np.expand_dims(img, axis=0)  # Add batch dimension (NHWC)
            yield img
        except Exception as e:
            print(f"Warning: Failed to load {img_path}: {e}")
            yield np.random.rand(1, imgsz, imgsz, 3).astype(np.float32)


def convert_onnx_to_tflite_int8(
    onnx_path: str,
    output_dir: str,
    coco_root: str,
    imgsz: int = 320,
    num_calibration_samples: int = 200
) -> str:
    """
    Convert ONNX model to TFLite INT8.
    """
    import tensorflow as tf
    
    print("\n[1/3] Converting ONNX to TensorFlow SavedModel...")
    saved_model_dir = os.path.join(output_dir, "saved_model")
    
    # Use onnx2tf for conversion
    os.system(f"onnx2tf -i {onnx_path} -o {saved_model_dir} -osd")
    
    if not os.path.exists(saved_model_dir):
        raise RuntimeError(f"SavedModel conversion failed: {saved_model_dir} not created")
    
    print("\n[2/3] Creating representative dataset from COCO train...")
    
    def representative_dataset_gen():
        """Generator for calibration data."""
        for img in get_coco_calibration_images(coco_root, num_calibration_samples, imgsz):
            yield [img]
    
    print("\n[3/3] Quantizing to TFLite INT8...")
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset_gen
    
    # Full INT8 quantization
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    
    try:
        tflite_model = converter.convert()
    except Exception as e:
        print(f"Full INT8 quantization failed: {e}")
        print("Trying with hybrid quantization (float fallback)...")
        
        converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset_gen
        # Allow float fallback for unsupported ops
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
            tf.lite.OpsSet.TFLITE_BUILTINS
        ]
        tflite_model = converter.convert()
    
    # Save model
    tflite_path = os.path.join(output_dir, "mobilevitv2_ssd_0.5_int8.tflite")
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    
    size_mb = len(tflite_model) / (1024 * 1024)
    print(f"\nTFLite INT8 model saved: {tflite_path}")
    print(f"  Model size: {size_mb:.2f} MB")
    
    return tflite_path


def export_mobilevitv2_ssd_tflite_int8(
    output_dir: str,
    coco_root: str,
    width_multiplier: float = 0.5,
    imgsz: int = 320,
    num_calibration_samples: int = 200
) -> str:
    """
    Full export pipeline: CVNets -> ONNX -> TFLite INT8
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print(f"MobileViTv2-SSD-{width_multiplier} TFLite INT8 Export")
    print("=" * 60)
    print(f"  Image size: {imgsz}x{imgsz}")
    print(f"  COCO root: {coco_root}")
    print(f"  Calibration samples: {num_calibration_samples}")
    print(f"  Output directory: {output_dir}")
    print("=" * 60)
    
    # Step 1: Load CVNets model
    print("\n[Step 1] Loading MobileViTv2-SSD model...")
    model, opts = load_mobilevitv2_ssd(width_multiplier)
    
    # Step 2: Export to ONNX
    print("\n[Step 2] Exporting to ONNX...")
    onnx_path = os.path.join(output_dir, f"mobilevitv2_ssd_{width_multiplier}.onnx")
    export_to_onnx(model, opts, onnx_path, imgsz)
    
    # Step 3: Convert to TFLite INT8
    print("\n[Step 3] Converting to TFLite INT8...")
    tflite_path = convert_onnx_to_tflite_int8(
        onnx_path,
        output_dir,
        coco_root,
        imgsz,
        num_calibration_samples
    )
    
    return tflite_path


if __name__ == "__main__":
    base_path = "."
    output_dir = os.path.join(base_path, "weights", "mobilevitv2_ssd_0.5_int8")
    
    # COCO dataset path - adjust if your COCO is elsewhere
    # Ultralytics default: ~/datasets/coco
    # Common alternatives: ./data/coco, /datasets/coco
    coco_root = os.path.expanduser("~/datasets/coco")
    
    # Check for alternative COCO locations
    alt_paths = [
        os.path.join(base_path, "data", "coco"),
        "/datasets/coco",
        os.path.expanduser("~/data/coco")
    ]
    
    for alt in alt_paths:
        if os.path.exists(os.path.join(alt, "train2017")):
            coco_root = alt
            break
    
    try:
        tflite_path = export_mobilevitv2_ssd_tflite_int8(
            output_dir=output_dir,
            coco_root=coco_root,
            width_multiplier=0.5,
            imgsz=320,
            num_calibration_samples=200
        )
        print(f"\nMobileViTv2-SSD-0.5 INT8 export complete: {tflite_path}")
    except Exception as e:
        print(f"\nExport failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
