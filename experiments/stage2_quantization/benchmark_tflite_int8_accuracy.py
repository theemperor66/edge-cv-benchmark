#!/usr/bin/env python3
"""
Benchmark accuracy of TFLite INT8 quantized models on COCO val dataset.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import cv2
from tqdm import tqdm

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

try:
    import tensorflow as tf
    TFLITE_AVAILABLE = True
except ImportError:
    TFLITE_AVAILABLE = False
    print("WARNING: TensorFlow not available. Install with: pip install tensorflow")

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("WARNING: onnxruntime not available. Install with: pip install onnxruntime")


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


def scale_coords(x1, y1, x2, y2, meta):
    """Scales xyxy coordinates back to original image size."""
    # Unpad
    x1 -= meta['pad_x']
    y1 -= meta['pad_y']
    x2 -= meta['pad_x']
    y2 -= meta['pad_y']

    # Unscale
    x1 /= meta['r']
    y1 /= meta['r']
    x2 /= meta['r']
    y2 /= meta['r']

    # Clip to original image dimensions
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(meta['orig_w'], x2)
    y2 = min(meta['orig_h'], y2)
    return x1, y1, x2, y2


def letterbox_image(image, new_shape=(640, 640), color=(114, 114, 114)):
    """Resize image with unchanged aspect ratio using padding."""
    shape = image.shape[:2]  # (h, w)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))  # (w, h)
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


def postprocess_shared(boxes, scores, meta, conf_threshold=0.001, iou_threshold=0.6, input_size=(640, 640)):
    """
    Shared post-processing for YOLOv8 outputs.
    Args:
        boxes: np.array of shape (N, 4) - cx, cy, w, h
        scores: np.array of shape (N, C) - class scores
        meta: dict containing scaling info
    """
    detections = []
    
    # Vectorized thresholding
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

        # Auto-detect coordinate format
        # If coordinates are already large (e.g. > 2.0), assume they are absolute and don't scale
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
            })
    return detections


class ONNXDetector:
    """ONNX detector wrapper for FP32 models."""
    
    def __init__(self, model_path: str, input_size=(640, 640), conf_threshold: float = 0.001, iou_threshold: float = 0.6):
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
    
    def preprocess(self, image):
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
    
    def predict(self, image):
        input_data, meta = self.preprocess(image)
        outputs = self.session.run(self.output_names, {self.input_name: input_data})
        
        # Parse outputs to get boxes and scores
        if len(outputs) == 1:
            output = outputs[0]
            if output.ndim == 3 and output.shape[1] < output.shape[2]:
                output = np.transpose(output, (0, 2, 1))
            predictions = output[0]
            boxes = predictions[:, :4]
            scores = predictions[:, 4:]
        else:
             raise ValueError(f"Unexpected number of outputs: {len(outputs)}")
             
        return postprocess_shared(boxes, scores, meta, self.conf_threshold, self.iou_threshold, self.input_size)


class TFLiteDetector:
    """TFLite detector wrapper for INT8 models."""
    
    def __init__(self, model_path: str, input_size=(640, 640), conf_threshold: float = 0.001, iou_threshold: float = 0.6):
        if not TFLITE_AVAILABLE:
            raise ImportError("TensorFlow is required")
        
        self.interpreter = tf.lite.Interpreter(
            model_path=str(model_path),
            num_threads=4,
            experimental_delegates=[]
        )
        self.interpreter.allocate_tensors()
        
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        self.input_size = input_size
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        
        print(f"    Model loaded: input shape = {self.input_details[0]['shape']}")
        print(f"    Input details: dtype={self.input_details[0]['dtype']}, quantization={self.input_details[0]['quantization']}")
        output_info = [f"shape={o['shape']}, dtype={o['dtype']}, quant={o['quantization']}" for o in self.output_details]
        print(f"    Output details: {output_info}")
    
    def preprocess(self, image):
        img_lb, r, (pad_x, pad_y) = letterbox_image(image, new_shape=self.input_size)
        
        img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
        img_normalized = img_rgb.astype(np.float32) / 255.0
        img_batch = np.expand_dims(img_normalized, axis=0)
        
        input_scale, input_zero_point = self.input_details[0]['quantization']
        if input_scale > 0:
            img_batch = (img_batch / input_scale + input_zero_point).astype(self.input_details[0]['dtype'])
        
        meta = {
            'r': r,
            'pad_x': pad_x,
            'pad_y': pad_y,
            'orig_w': int(image.shape[1]),
            'orig_h': int(image.shape[0]),
        }
        
        return img_batch, meta
    
    def predict(self, image):
        input_data, meta = self.preprocess(image)
        
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        
        outputs = []
        for output_detail in self.output_details:
            output_data = self.interpreter.get_tensor(output_detail['index'])
            out_scale, out_zero_point = output_detail['quantization']
            if out_scale > 0:
                output_float = (output_data.astype(np.float32) - out_zero_point) * out_scale
                outputs.append(output_float)
            else:
                outputs.append(output_data)
        
        # Parse outputs
        if len(outputs) == 1:
            output = outputs[0]
            if output.ndim == 3 and output.shape[1] < output.shape[2]:
                output = np.transpose(output, (0, 2, 1))
            predictions = output[0]
            boxes = predictions[:, :4]
            scores = predictions[:, 4:]
            
        elif len(outputs) == 2:
            # Helper to normalize shape to [8400, C]
            def norm_shape(t):
                if t.ndim == 3:
                    if t.shape[1] < t.shape[2]: # [1, C, N] -> [1, N, C]
                        t = np.transpose(t, (0, 2, 1))
                    return t[0] # [N, C]
                return t
            
            p1 = norm_shape(outputs[0])
            p2 = norm_shape(outputs[1])
            
            if p1.shape[1] == 4:
                boxes = p1
                scores = p2
            else:
                boxes = p2
                scores = p1
        else:
            raise ValueError(f"Unexpected number of outputs: {len(outputs)}")

        return postprocess_shared(boxes, scores, meta, self.conf_threshold, self.iou_threshold, self.input_size)
        self.interpreter.invoke()
        
        outputs = []
        for output_detail in self.output_details:
            output_data = self.interpreter.get_tensor(output_detail['index'])
            out_scale, out_zero_point = output_detail['quantization']
            if out_scale > 0:
                output_float = (output_data.astype(np.float32) - out_zero_point) * out_scale
                outputs.append(output_float)
            else:
                outputs.append(output_data)
        
        # Debug first few inferences
        if not hasattr(self, '_debug_printed'):
            print(f"\nDEBUG: Model Output Shapes: {[o.shape for o in outputs]}")
            print(f"DEBUG: First output sample range: min={np.min(outputs[0])}, max={np.max(outputs[0])}")
            self._debug_printed = True

        return self.postprocess_yolo(outputs, meta, conf_threshold=self.conf_threshold, iou_threshold=self.iou_threshold)


def evaluate_model(model_path, dataset, model_name, input_size=(640, 640)):
    """Evaluate a TFLite or ONNX model on the dataset."""
    print(f"\n  Loading model from {model_path}...")
    
    if str(model_path).endswith('.onnx'):
        detector = ONNXDetector(model_path, input_size=input_size)
    else:
        detector = TFLiteDetector(model_path, input_size=input_size)
    
    print(f"  Running evaluation on {len(dataset)} images...")
    results = []
    
    # for idx, sample in enumerate(dataset.samples):
    for idx, sample in enumerate(tqdm(dataset.samples, desc="Evaluating")):
        image_id = sample['image_id']
        image_path = sample['image_path']
        
        image = cv2.imread(image_path)
        if image is None:
            continue
        
        detections = detector.predict(image)
        
        for det in detections:
            results.append({
                'image_id': image_id,
                'category_id': det['category_id'],
                'bbox': det['bbox'],
                'score': det['score']
            })
    
    print("\n  Computing COCO metrics...")
    coco_gt = dataset.coco
    
    if len(results) == 0:
        print("  WARNING: No detections found!")
        return {
            'map_50': 0.0,
            'map_50_95': 0.0,
            'precision': 0.0,
            'recall': 0.0
        }
    
    coco_dt = coco_gt.loadRes(results)
    coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
    coco_eval.params.imgIds = sorted({r['image_id'] for r in results})
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    
    metrics = {
        'map_50_95': float(coco_eval.stats[0]),
        'map_50': float(coco_eval.stats[1]),
        'precision': float(coco_eval.stats[0]),
        'recall': float(coco_eval.stats[8])
    }
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Benchmark TFLite INT8 models accuracy')
    parser.add_argument('--dataset-root', type=str, default='datasets/coco_val', help='COCO dataset root')
    parser.add_argument('--annotation-file', type=str, default='annotations/instances_val2017.json')
    parser.add_argument('--images-dir', type=str, default='val2017')
    parser.add_argument('--limit', type=int, default=2000, help='Limit number of images')
    parser.add_argument('--output', type=str, default='results_tflite_int8_accuracy_2000.json')
    parser.add_argument(
        '--models',
        type=str,
        default='',
        help='Optional model filter (comma-separated names). Example: yolov8s_int8,yolo12s_int8'
    )
    parser.add_argument(
        '--tflite-dir',
        type=str,
        default='',
        help='Auto-discover and evaluate every *.tflite in this dir (model name = filename stem). '
             'Use for the Colab-exported PTQ/QAT bundle, e.g. --tflite-dir int8_models_v2'
    )
    args = parser.parse_args()
    
    print(f"Loading COCO dataset from {args.dataset_root}...")
    dataset = COCODataset(
        root_path=args.dataset_root,
        annotation_file=args.annotation_file,
        images_dir=args.images_dir
    )
    dataset.load()
    
    if args.limit and args.limit < len(dataset.samples):
        import random
        random.seed(42)
        dataset.samples = random.sample(dataset.samples, args.limit)
        print(f"Limited to {args.limit} random images (seed=42)")
    
    print(f"Dataset loaded: {len(dataset)} images")
    
    if args.tflite_dir:
        import glob as _glob
        files = sorted(_glob.glob(str(Path(args.tflite_dir) / "*.tflite")))
        if not files:
            raise ValueError(f"No .tflite files found in --tflite-dir {args.tflite_dir}")
        models = [(Path(f).stem, f, (640, 640)) for f in files]   # name = filename stem; same decode/NMS/subset
        print(f"Auto-discovered {len(models)} tflite models in {args.tflite_dir}:")
        for n, p, _ in models:
            print(f"    {n:46} <- {p}")
    else:
        models = [
            ("yolov8s_int8", "int8_models/yolov8s_int8.tflite", (640, 640)),
            ("yolov8s_fp32", "yolov8s.onnx", (640, 640)),
        ]

    if args.models:
        selected = {m.strip() for m in args.models.split(',') if m.strip()}
        models = [t for t in models if t[0] in selected]
        if not models:
            raise ValueError(f"No models matched --models={args.models}")
    
    results = {}
    out_path = Path(args.output); out_path.parent.mkdir(parents=True, exist_ok=True)
    def _save():                       # incremental: persist after every model so a long run can't lose everything
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2)

    for i, (model_name, model_path, input_size) in enumerate(models, 1):
        print(f"\n{'='*60}")
        print(f"[{i}/{len(models)}] Testing: {model_name} @ {input_size[0]}x{input_size[1]}")
        print(f"{'='*60}")
        
        full_path = Path(model_path)
        if not full_path.exists():
            print(f"  Model file not found: {full_path}")
            results[model_name] = {
                "error": f"Model file not found: {full_path}",
                "timestamp": datetime.now().isoformat()
            }
            continue
        
        try:
            metrics = evaluate_model(full_path, dataset, model_name, input_size)
            metrics['resolution'] = f"{input_size[0]}x{input_size[1]}"
            metrics['timestamp'] = datetime.now().isoformat()
            metrics['model_type'] = 'tflite_int8' if str(full_path).endswith('.tflite') else 'onnx_fp32'
            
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
                "timestamp": datetime.now().isoformat()
            }
        _save()                        # persist after each model (success or error)

    output_path = out_path
    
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
