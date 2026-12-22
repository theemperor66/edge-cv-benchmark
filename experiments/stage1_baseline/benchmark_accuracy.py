
import sys
import os
import json
import torch
import numpy as np
import ssl
from pathlib import Path
from tqdm import tqdm

# Disable SSL verification for model downloads
ssl._create_default_https_context = ssl._create_unverified_context

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from edgebench.models.model_factory import create_detector
from edgebench.evaluation.dataset import COCODataset
from edgebench.evaluation.accuracy import evaluate_model_on_dataset

def run_accuracy_benchmark(dataset_root, annotation_file, images_dir, output_file="accuracy_results.json", limit=None):
    
    # Models to benchmark (only models with pre-trained COCO weights)
    # Using standard input sizes as per literature
    models_to_test = [
        'mobilenetv3_ssd',      # 320x320 - Pre-trained torchvision SSDLite
        'mobilevitv2_ssd_0.5',  # 256x256 - Apple CVNets (2M params)
        'mobilevitv2_ssd_1.0',  # 256x256 - Apple CVNets (5.6M params)
        'detr',                 # 800x800 - Pre-trained transformer detector  
        'yolov5n',              # 640x640
        'yolov5s',              # 640x640
        'yolov8n',              # 640x640
        'yolov8s',              # 640x640
        'yolo_nas_s',           # 640x640 - YOLO-NAS S via Ultralytics
    ]
    
    results = {}
    
    print(f"Loading dataset from {dataset_root}...")
    try:
        dataset = COCODataset(
            root_path=dataset_root,
            annotation_file=annotation_file,
            images_dir=images_dir
        )
        print(f"DEBUG: Dataset images_dir resolved to: {dataset.images_dir}")
        dataset.load()
        # Limit dataset size if specified - use fixed seed for reproducibility
        if limit and limit < len(dataset.samples):
            import random
            random.seed(42)  # Fixed seed so all models use the same subset
            dataset.samples = random.sample(dataset.samples, limit)
            print(f"Limited to {limit} random images (seed=42)")
        if len(dataset) > 0:
             print(f"DEBUG: First sample file path: {dataset.samples[0].file_path}")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    for model_name in models_to_test:
        print(f"\nBenchmarking {model_name}...")
        try:
            # Create detector
            detector = create_detector(model_name, variant="fp32")
            
            # Evaluate - don't resize here, let detectors handle preprocessing
            # This ensures boxes are correctly scaled back to original coordinates
            print(f"Running evaluation on {len(dataset)} images...")
            eval_result = evaluate_model_on_dataset(
                detector=detector,
                dataset=dataset,
                resize_to=None,  # Detectors handle their own preprocessing
                show_progress=True
            )
            
            # Store results
            metrics = eval_result.to_dict()
            print(f"Results for {model_name}:")
            print(f"  mAP@0.5: {metrics['map_50']:.4f}")
            print(f"  mAP@0.5:0.95: {metrics['map_50_95']:.4f}")
            
            results[model_name] = metrics
            
        except Exception as e:
            print(f"Failed to benchmark {model_name}: {e}")
            import traceback
            traceback.print_exc()
            results[model_name] = {"error": str(e)}

    # Save results
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_file}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--val', action='store_true', help='Use COCO val2017 (proper evaluation)')
    parser.add_argument('--limit', type=int, default=500, help='Limit number of images')
    args = parser.parse_args()
    
    if args.val:
        # COCO val2017 - proper evaluation dataset (not used in training)
        dataset_root = "datasets/coco_val"
        annotation_file = "annotations/instances_val2017.json"
        images_dir = "val2017"
        output_file = "accuracy_results_val.json"
    else:
        # COCO128 - subset of training data
        dataset_root = "datasets/coco128"
        annotation_file = "annotations/instances_train2017.json"
        images_dir = "images/train2017"
        output_file = "accuracy_results.json"
    
    run_accuracy_benchmark(dataset_root, annotation_file, images_dir, output_file, limit=args.limit)
