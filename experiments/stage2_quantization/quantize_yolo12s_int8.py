#!/usr/bin/env python3
"""
Quantize YOLO12s to INT8 using 200 COCO train images for calibration.
Uses NNCF (Neural Network Compression Framework) for quantization.
"""

import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
import openvino as ov
import nncf


def load_calibration_images(data_dir, num_images=200, img_size=640):
    """Load and preprocess calibration images."""
    # Try multiple paths for COCO images
    possible_paths = [
        Path(data_dir) / "images" / "train2017",
        Path(data_dir) / "train2017",
        Path(data_dir) / "images" / "val2017",
        Path(data_dir) / "val2017",
    ]
    
    images_dir = None
    for path in possible_paths:
        if path.exists() and len(list(path.glob("*.jpg"))) > 0:
            images_dir = path
            break
    
    if images_dir is None:
        raise ValueError(f"No COCO images found in {data_dir}")
    
    # Get first N images
    image_paths = sorted(list(images_dir.glob("*.jpg")))[:num_images]
    print(f"Found {len(image_paths)} calibration images from {images_dir}")
    
    calibration_data = []
    for img_path in tqdm(image_paths, desc="Loading calibration images"):
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        
        # Resize to input size
        image = cv2.resize(image, (img_size, img_size))
        
        # Convert to RGB and normalize
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0
        
        # Transpose to NCHW
        image = np.transpose(image, (2, 0, 1))
        image = np.expand_dims(image, axis=0)
        
        calibration_data.append(image)
    
    return calibration_data


def quantize_to_int8(onnx_model_path, output_dir, calibration_data_dir):
    """Quantize model to INT8 using NNCF."""
    
    # Load OpenVINO model
    print(f"Loading model from {onnx_model_path}...")
    ov_model = ov.convert_model(onnx_model_path)
    
    # Load calibration data
    print("Loading calibration data...")
    calibration_data = load_calibration_images(calibration_data_dir, num_images=200, img_size=640)
    
    # Create NNCF dataset
    def transform_fn(data_item):
        return data_item
    
    calibration_dataset = nncf.Dataset(calibration_data, transform_fn)
    
    # Configure quantization
    print("Configuring INT8 quantization...")
    quantized_model = nncf.quantize(
        ov_model,
        calibration_dataset,
        subset_size=200,
    )
    
    # Save quantized model
    print(f"Saving quantized model to {output_dir}...")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    ov.save_model(quantized_model, str(output_dir / 'yolo12s.xml'), compress_to_fp16=False)
    
    print("INT8 quantization complete!")
    print(f"Model saved to {output_dir / 'yolo12s.xml'}")
    
    return quantized_model


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Quantize YOLO12s to INT8')
    parser.add_argument('--onnx-model', type=str, default='yolo12s.onnx', help='Path to ONNX model')
    parser.add_argument('--output-dir', type=str, default='yolo12s_int8_openvino_model', help='Output directory')
    parser.add_argument('--calibration-data', type=str, default='/root/pqt_export/datasets/coco', help='COCO dataset path')
    args = parser.parse_args()
    
    quantize_to_int8(args.onnx_model, args.output_dir, args.calibration_data)


if __name__ == "__main__":
    main()
