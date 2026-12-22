#!/usr/bin/env python3
"""
Run accuracy measurements on Mac for baseline models.
Adapted from run_baseline_experiment.py to measure accuracy locally instead of latency/energy on Pi.
Uses the same model configurations as the baseline experiment.
"""

import argparse
import json
import os
import ssl
import sys
from datetime import datetime
from pathlib import Path

# Disable SSL verification for model downloads
ssl._create_default_https_context = ssl._create_unverified_context

sys.path.insert(0, str(Path(__file__).parent.parent))

from edgebench.models.model_factory import create_detector
from edgebench.evaluation.dataset import COCODataset
from edgebench.evaluation.accuracy import evaluate_model_on_dataset

# All models to test - same as baseline experiment
BASELINE_MODELS = [
    # Pure CNN models
    ("mobilenetv3_ssd", (320, 320)),
    ("yolov5n", (640, 640)),
    ("yolov5s", (640, 640)),
    ("yolov8n", (640, 640)),
    ("yolov8s", (640, 640)),
    ("yolo12n", (640, 640)),
    ("yolo_nas_s", (640, 640)),
    # Hybrid models (CNN + Transformer)
    ("mobilevitv2_ssd_0.5", (320, 320)),
    ("mobilevitv2_ssd_1.0", (320, 320)),
    ("detr", (512, 512)),
    ("rtdetr_l", (640, 640)),
    # Pure Transformer models
    ("vitdet_b", (512, 512)),
]


def parse_args():
    parser = argparse.ArgumentParser(description='Run accuracy measurements on Mac for baseline models')
    parser.add_argument('--dataset-root', type=str, default='datasets/coco_val', help='COCO dataset root')
    parser.add_argument('--annotation-file', type=str, default='annotations/instances_val2017.json', help='Annotation file')
    parser.add_argument('--images-dir', type=str, default='val2017', help='Images directory')
    parser.add_argument('--limit', type=int, default=500, help='Limit number of images (for speed)')
    parser.add_argument('--output', type=str, default='results/stage1/accuracy_results_val.json', help='Output JSON file')
    parser.add_argument('--skip-models', type=str, nargs='*', default=[], help='Models to skip')
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Load dataset
    print(f"Loading COCO dataset from {args.dataset_root}...")
    try:
        dataset = COCODataset(
            root_path=args.dataset_root,
            annotation_file=args.annotation_file,
            images_dir=args.images_dir
        )
        dataset.load()
        
        # Limit dataset size if specified - use fixed seed for reproducibility
        if args.limit and args.limit < len(dataset.samples):
            import random
            random.seed(42)
            dataset.samples = random.sample(dataset.samples, args.limit)
            print(f"Limited to {args.limit} random images (seed=42)")
        
        print(f"Dataset loaded: {len(dataset)} images")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Filter models to test
    models_to_test = [(name, res) for name, res in BASELINE_MODELS if name not in args.skip_models]
    
    print(f"\n{'='*60}")
    print(f"Running accuracy measurements for {len(models_to_test)} models")
    print(f"{'='*60}\n")
    
    results = {}
    
    for i, (model_name, resolution) in enumerate(models_to_test, 1):
        print(f"\n{'='*60}")
        print(f"[{i}/{len(models_to_test)}] Testing: {model_name} @ {resolution[0]}x{resolution[1]}")
        print(f"{'='*60}")
        
        try:
            # Create detector with specified resolution
            print(f"  Loading model...")
            detector = create_detector(model_name, variant="fp32", input_size=resolution)
            
            # Run evaluation
            print(f"  Running evaluation on {len(dataset)} images...")
            eval_result = evaluate_model_on_dataset(
                detector=detector,
                dataset=dataset,
                resize_to=None,
                show_progress=True
            )
            
            # Store results
            metrics = eval_result.to_dict()
            metrics['resolution'] = f"{resolution[0]}x{resolution[1]}"
            metrics['timestamp'] = datetime.now().isoformat()
            
            print(f"\n  Results for {model_name}:")
            print(f"    mAP@0.5: {metrics['map_50']:.4f}")
            print(f"    mAP@0.5:0.95: {metrics['map_50_95']:.4f}")
            print(f"    Precision: {metrics['precision']:.4f}")
            print(f"    Recall: {metrics['recall']:.4f}")
            
            results[model_name] = metrics
            
        except Exception as e:
            print(f"\n  Failed to benchmark {model_name}: {e}")
            import traceback
            traceback.print_exc()
            results[model_name] = {
                "error": str(e),
                "resolution": f"{resolution[0]}x{resolution[1]}",
                "timestamp": datetime.now().isoformat()
            }
    
    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Results saved to {output_path}")
    print(f"{'='*60}\n")
    
    # Print summary
    print("Summary:")
    for model_name, metrics in results.items():
        if 'error' in metrics:
            print(f"  {model_name}: ERROR - {metrics['error']}")
        else:
            print(f"  {model_name}: mAP@0.5={metrics['map_50']:.4f}, mAP@0.5:0.95={metrics['map_50_95']:.4f}")


if __name__ == "__main__":
    main()
