#!/usr/bin/env python3
"""
Run baseline accuracy for YOLOv8s and YOLO12s using the custom
letterbox + post-processing pipeline (ONNX models).
Standalone version to avoid importing heavy frameworks via edgebench.models.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Dict, Any

import cv2
import numpy as np
from tqdm import tqdm

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("WARNING: onnxruntime not available. Install with: pip install onnxruntime")

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# COCO class names (80 classes)
COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
    'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
    'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
    'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
    'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
    'toothbrush'
]

# Mapping from 0-79 class indices to COCO 1-90 category IDs
COCO80_TO_91 = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
    35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
    56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
    67, 70, 72, 73, 74, 75, 76, 77, 78, 79,
    80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
]

class COCODataset:
    """Simple COCO dataset loader."""
    
    def __init__(self, root_path, annotation_file='annotations/instances_val2017.json', images_dir='val2017'):
        self.root_path = Path(root_path)
        self.annotation_file = self.root_path / annotation_file
        self.images_dir = self.root_path / images_dir
        self.coco = None
        self.samples = []
    
    def load(self):
        """Load COCO annotations."""
        print(f"Loading annotations from {self.annotation_file}...")
        self.coco = COCO(str(self.annotation_file))
        image_ids = self.coco.getImgIds()
        
        for img_id in image_ids:
            img_info = self.coco.loadImgs(img_id)[0]
            self.samples.append({
                'image_id': img_id,
                'image_path': str(self.images_dir / img_info['file_name']),
                'width': img_info['width'],
                'height': img_info['height']
            })
        
        print(f"Loaded {len(self.samples)} images with {len(self.coco.getCatIds())} classes")
    
    def __len__(self):
        return len(self.samples)


def scale_coords(x1: float, y1: float, x2: float, y2: float, meta: dict) -> Tuple[float, float, float, float]:
    """Scales xyxy coordinates back to original image size."""
    x1 -= meta['pad_x']
    y1 -= meta['pad_y']
    x2 -= meta['pad_x']
    y2 -= meta['pad_y']

    x1 /= meta['r']
    y1 /= meta['r']
    x2 /= meta['r']
    y2 /= meta['r']

    x1 = max(0.0, x1)
    y1 = max(0.0, y1)
    x2 = min(float(meta['orig_w']), x2)
    y2 = min(float(meta['orig_h']), y2)
    return x1, y1, x2, y2


def letterbox_image(image: np.ndarray, new_shape: Tuple[int, int] = (640, 640), color: Tuple[int, int, int] = (114, 114, 114)) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resize image with unchanged aspect ratio using padding."""
    shape = image.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return image, r, (left, top)


def postprocess_shared(
    boxes: np.ndarray,
    scores: np.ndarray,
    meta: dict,
    conf_threshold: float = 0.001,
    iou_threshold: float = 0.6,
    input_size: Tuple[int, int] = (640, 640)
) -> List[Dict[str, Any]]:
    """
    Shared post-processing for YOLO outputs.
    Returns list of dicts with keys: bbox, score, category_id (COCO 90-class ID)
    """
    detections = []

    class_ids_all = np.argmax(scores, axis=1)
    max_scores_all = np.max(scores, axis=1)
    mask = max_scores_all >= conf_threshold

    if not np.any(mask):
        return detections

    filtered_boxes = boxes[mask]
    filtered_scores = max_scores_all[mask]
    filtered_class_ids = class_ids_all[mask]

    boxes_xywh = []
    det_scores = []
    class_ids = []

    for i in range(len(filtered_boxes)):
        x_center, y_center, width, height = filtered_boxes[i]
        conf = float(filtered_scores[i])
        class_id = int(filtered_class_ids[i])

        width = float(width)
        height = float(height)
        if width <= 0.0 or height <= 0.0:
            continue

        is_normalized = (x_center <= 2.0 and y_center <= 2.0 and width <= 2.0 and height <= 2.0)
        if is_normalized:
            x_center *= input_size[0]
            y_center *= input_size[1]
            width *= input_size[0]
            height *= input_size[1]

        x1 = float(x_center - width / 2)
        y1 = float(y_center - height / 2)
        x2 = float(x_center + width / 2)
        y2 = float(y_center + height / 2)

        x1, y1, x2, y2 = scale_coords(x1, y1, x2, y2, meta)
        ww = float(x2 - x1)
        hh = float(y2 - y1)
        if ww <= 0.0 or hh <= 0.0:
            continue

        boxes_xywh.append([float(x1), float(y1), ww, hh])
        det_scores.append(conf)
        class_ids.append(class_id)

    if not boxes_xywh:
        return detections

    boxes_xywh = np.array(boxes_xywh, dtype=np.float32)
    det_scores = np.array(det_scores, dtype=np.float32)
    class_ids = np.array(class_ids, dtype=np.int32)

    for cls in np.unique(class_ids):
        cls_mask = class_ids == cls
        cls_boxes = boxes_xywh[cls_mask].tolist()
        cls_scores = det_scores[cls_mask].tolist()

        indices = cv2.dnn.NMSBoxes(cls_boxes, cls_scores, conf_threshold, iou_threshold)
        if len(indices) == 0:
            continue

        indices = np.array(indices).reshape(-1).tolist()
        for idx in indices:
            coco_cat = COCO80_TO_91[int(cls)] if 0 <= int(cls) < len(COCO80_TO_91) else int(cls) + 1
            x, y, w, h = cls_boxes[idx]
            detections.append({
                'bbox': [float(x), float(y), float(w), float(h)],
                'score': float(cls_scores[idx]),
                'category_id': int(coco_cat),
                'image_id': None # To be filled by caller
            })

    return detections


class ONNXYOLODetector:
    """ONNX detector wrapper for YOLO models with custom pipeline."""

    def __init__(
        self,
        model_path: str,
        input_size: Tuple[int, int] = (640, 640),
        conf_threshold: float = 0.001,
        iou_threshold: float = 0.6,
    ) -> None:
        if not ONNX_AVAILABLE:
            raise ImportError("onnxruntime is required")

        self.session = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

        self.input_size = input_size
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)

        print(f"    Model loaded: inputs={[i.name for i in self.session.get_inputs()]}")
        print(f"    Output names: {self.output_names}")

    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, dict]:
        img_lb, r, (pad_x, pad_y) = letterbox_image(image, new_shape=self.input_size)

        img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
        img_normalized = img_rgb.astype(np.float32) / 255.0
        img_batch = np.expand_dims(img_normalized, axis=0)
        img_batch = np.transpose(img_batch, (0, 3, 1, 2))

        meta = {
            'r': r,
            'pad_x': pad_x,
            'pad_y': pad_y,
            'orig_w': int(image.shape[1]),
            'orig_h': int(image.shape[0]),
        }

        return img_batch, meta

    @staticmethod
    def _split_outputs(outputs: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        if len(outputs) == 1:
            output = outputs[0]
            if output.ndim == 3 and output.shape[1] < output.shape[2]:
                output = np.transpose(output, (0, 2, 1))
            predictions = output[0]
            boxes = predictions[:, :4]
            scores = predictions[:, 4:]
            return boxes, scores

        if len(outputs) == 2:
            def norm_shape(t: np.ndarray) -> np.ndarray:
                if t.ndim == 3:
                    if t.shape[1] < t.shape[2]:
                        t = np.transpose(t, (0, 2, 1))
                    return t[0]
                return t

            p1 = norm_shape(outputs[0])
            p2 = norm_shape(outputs[1])

            if p1.shape[1] == 4:
                return p1, p2
            return p2, p1

        raise ValueError(f"Unexpected number of outputs: {len(outputs)}")

    def predict(self, image: np.ndarray) -> List[Dict[str, Any]]:
        input_data, meta = self.preprocess(image)
        outputs = self.session.run(self.output_names, {self.input_name: input_data})
        boxes, scores = self._split_outputs(outputs)
        return postprocess_shared(boxes, scores, meta, self.conf_threshold, self.iou_threshold, self.input_size)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run custom-pipeline accuracy for YOLOv8s/yolo12s ONNX models')
    parser.add_argument('--dataset-root', type=str, default='datasets/coco_val')
    parser.add_argument('--annotation-file', type=str, default='annotations/instances_val2017.json')
    parser.add_argument('--images-dir', type=str, default='val2017')
    parser.add_argument('--limit', type=int, default=2000, help='Limit number of images')
    parser.add_argument(
        '--output',
        type=str,
        default='results/stage1/accuracy_results_val_custom_yolo.json',
    )
    parser.add_argument('--conf-threshold', type=float, default=0.001)
    parser.add_argument('--iou-threshold', type=float, default=0.6)
    parser.add_argument('--models', type=str, default='', help='Optional model filter (comma-separated)')
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Loading COCO dataset from {args.dataset_root}...")
    dataset = COCODataset(
        root_path=args.dataset_root,
        annotation_file=args.annotation_file,
        images_dir=args.images_dir,
    )
    dataset.load()

    if args.limit and args.limit < len(dataset.samples):
        import random
        random.seed(42)
        dataset.samples = random.sample(dataset.samples, args.limit)
        print(f"Limited to {args.limit} random images (seed=42)")

    print(f"Dataset loaded: {len(dataset)} images")

    models = [
        ("yolov8s", "yolov8s.onnx", (640, 640)),
        ("yolo12s", "yolo12s.onnx", (640, 640)),
    ]

    if args.models:
        selected = {m.strip() for m in args.models.split(',') if m.strip()}
        models = [t for t in models if t[0] in selected]
        if not models:
            raise ValueError(f"No models matched --models={args.models}")

    results = {}

    for i, (model_name, model_path, input_size) in enumerate(models, 1):
        print(f"\n{'='*60}")
        print(f"[{i}/{len(models)}] Testing: {model_name} @ {input_size[0]}x{input_size[1]}")
        print(f"{'='*60}")

        full_path = Path(model_path)
        if not full_path.exists():
            print(f"  Model file not found: {full_path}")
            results[model_name] = {
                "error": f"Model file not found: {full_path}",
                "timestamp": datetime.now().isoformat(),
            }
            continue

        try:
            detector = ONNXYOLODetector(
                model_path=str(full_path),
                input_size=input_size,
                conf_threshold=args.conf_threshold,
                iou_threshold=args.iou_threshold,
            )
        except ImportError as e:
            print(f"Failed to init detector: {e}")
            return

        print(f"  Running evaluation on {len(dataset)} images...")
        
        all_detections = []
        for sample in tqdm(dataset.samples, desc="Evaluating"):
            image_id = sample['image_id']
            image_path = sample['image_path']
            
            image = cv2.imread(image_path)
            if image is None:
                continue
            
            detections = detector.predict(image)
            
            for det in detections:
                det['image_id'] = image_id
                all_detections.append(det)

        print("\n  Computing COCO metrics...")
        
        if not all_detections:
            print("  WARNING: No detections found!")
            metrics = {
                'map_50': 0.0,
                'map_50_95': 0.0,
                'precision': 0.0,
                'recall': 0.0
            }
        else:
            coco_gt = dataset.coco
            coco_dt = coco_gt.loadRes(all_detections)
            coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
            coco_eval.params.imgIds = sorted({d['image_id'] for d in all_detections})
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()
            
            metrics = {
                'map_50_95': float(coco_eval.stats[0]),
                'map_50': float(coco_eval.stats[1]),
                'precision': float(coco_eval.stats[0]), # Standard COCO precision is mAP
                'recall': float(coco_eval.stats[8])
            }

        metrics['resolution'] = f"{input_size[0]}x{input_size[1]}"
        metrics['timestamp'] = datetime.now().isoformat()
        metrics['pipeline'] = 'custom_letterbox_postprocess'
        metrics['model_path'] = str(full_path)

        print(f"\n  Results for {model_name}:")
        print(f"    mAP@0.5: {metrics['map_50']:.4f}")
        print(f"    mAP@0.5:0.95: {metrics['map_50_95']:.4f}")
        print(f"    Precision: {metrics['precision']:.4f}")
        print(f"    Recall: {metrics['recall']:.4f}")

        results[model_name] = metrics

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Results saved to {output_path}")
    print(f"{'='*60}\n")

    print("Summary:")
    for model_name, metrics in results.items():
        if 'error' in metrics:
            print(f"  {model_name}: ERROR - {metrics['error']}")
        else:
            print(f"  {model_name}: mAP@0.5={metrics['map_50']:.4f}, mAP@0.5:0.95={metrics['map_50_95']:.4f}")


if __name__ == "__main__":
    main()
