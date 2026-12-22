#!/usr/bin/env python3
"""
Benchmark accuracy of OpenVINO INT8 quantized models on COCO val dataset.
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
    from ultralytics import RTDETR
    ULTRALYTICS_AVAILABLE = True
except Exception:
    ULTRALYTICS_AVAILABLE = False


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


try:
    import openvino as ov
    OPENVINO_AVAILABLE = True
except ImportError:
    OPENVINO_AVAILABLE = False
    print("WARNING: OpenVINO not available. Install with: pip install openvino")


class OpenVINODetector:
    """OpenVINO detector wrapper for INT8 models."""
    
    def __init__(self, model_path: str, input_size=(640, 640), conf_threshold: float = 0.001, iou_threshold: float = 0.6):
        if not OPENVINO_AVAILABLE:
            raise ImportError("OpenVINO is required")
        
        self.core = ov.Core()
        self.model = self.core.read_model(str(model_path))
        self.compiled_model = self.core.compile_model(self.model, "CPU")
        self.infer_request = self.compiled_model.create_infer_request()
        self.input_layer = self.compiled_model.input(0)
        self.output_layer = self.compiled_model.output(0)
        self.input_size = input_size
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)

        # Heuristic model-type detection for preprocessing/postprocessing.
        # ViTDet export produces 3 outputs: boxes, scores, classes.
        self.model_type = "generic"
        try:
            if len(self.compiled_model.outputs) == 3:
                self.model_type = "vitdet"
        except Exception:
            pass

        try:
            input_shape = self.input_layer.shape
        except Exception:
            input_shape = self.input_layer.partial_shape

        try:
            output_shape = self.output_layer.shape
        except Exception:
            output_shape = self.output_layer.partial_shape

        print(f"    Model loaded: input shape = {input_shape}, output shape = {output_shape}")
        
    def _letterbox(self, image, new_shape=(640, 640), color=(114, 114, 114)):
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

    def preprocess(self, image):
        # ViTDet export in this repo uses a fixed square input (e.g. 512x512) without dynamic resizing.
        # To stay consistent, we do a direct resize (no letterbox), and later scale boxes back.
        if self.model_type == "vitdet":
            target_w, target_h = int(self.input_size[0]), int(self.input_size[1])
            img_rs = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

            img_f = img_rs.astype(np.float32)  # BGR 0..255
            img_transposed = np.transpose(img_f, (2, 0, 1))
            img_batch = np.expand_dims(img_transposed, axis=0)

            meta = {
                'orig_w': int(image.shape[1]),
                'orig_h': int(image.shape[0]),
                'scale_x': float(image.shape[1]) / float(target_w),
                'scale_y': float(image.shape[0]) / float(target_h),
            }
            return img_batch, meta

        img_lb, r, (pad_x, pad_y) = self._letterbox(image, new_shape=self.input_size)

        img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
        img_normalized = img_rgb.astype(np.float32) / 255.0
        img_transposed = np.transpose(img_normalized, (2, 0, 1))
        img_batch = np.expand_dims(img_transposed, axis=0)

        meta = {
            'r': r,
            'pad_x': pad_x,
            'pad_y': pad_y,
            'orig_w': int(image.shape[1]),
            'orig_h': int(image.shape[0]),
        }

        return img_batch, meta
    
    def _scale_xywh_back(self, x, y, w, h, meta):
        r = meta['r']
        pad_x = meta['pad_x']
        pad_y = meta['pad_y']

        x = (x - pad_x) / r
        y = (y - pad_y) / r
        w = w / r
        h = h / r

        x = max(0.0, min(x, meta['orig_w'] - 1.0))
        y = max(0.0, min(y, meta['orig_h'] - 1.0))
        w = max(0.0, min(w, meta['orig_w'] - x))
        h = max(0.0, min(h, meta['orig_h'] - y))
        return x, y, w, h

    def _scale_xyxy_back(self, x1, y1, x2, y2, meta):
        r = meta['r']
        pad_x = meta['pad_x']
        pad_y = meta['pad_y']

        x1 = (x1 - pad_x) / r
        y1 = (y1 - pad_y) / r
        x2 = (x2 - pad_x) / r
        y2 = (y2 - pad_y) / r

        x1 = max(0.0, min(x1, meta['orig_w'] - 1.0))
        y1 = max(0.0, min(y1, meta['orig_h'] - 1.0))
        x2 = max(0.0, min(x2, meta['orig_w'] - 1.0))
        y2 = max(0.0, min(y2, meta['orig_h'] - 1.0))

        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1

        return x1, y1, x2, y2

    def postprocess_yolo(self, outputs, meta, conf_threshold=0.001, iou_threshold=0.6):
        """Post-process YOLO outputs to get detections."""
        detections = []

        output = outputs[0]
        if output.ndim == 3 and output.shape[1] < output.shape[2]:
            output = np.transpose(output, (0, 2, 1))

        predictions = output[0]

        boxes_xywh = []
        scores = []
        class_ids = []

        for det in predictions:
            det_len = int(det.shape[0])
            if det_len < 6:
                continue

            if det_len == 84:
                x_center, y_center, width, height = det[:4]
                class_scores = det[4:]
                class_id = int(np.argmax(class_scores))
                conf = float(class_scores[class_id])
            else:
                x_center, y_center, width, height = det[:4]
                obj_conf = float(det[4])
                class_scores = det[5:]
                class_id = int(np.argmax(class_scores))
                conf = obj_conf * float(class_scores[class_id])

            if conf < conf_threshold:
                continue

            width = float(width)
            height = float(height)
            if width <= 0.0 or height <= 0.0:
                continue

            # Convert center-xywh (in letterboxed space) to xyxy, then unletterbox/clamp and back to xywh
            x1 = float(x_center - width / 2)
            y1 = float(y_center - height / 2)
            x2 = float(x_center + width / 2)
            y2 = float(y_center + height / 2)

            x1, y1, x2, y2 = self._scale_xyxy_back(x1, y1, x2, y2, meta)
            ww = float(x2 - x1)
            hh = float(y2 - y1)
            if ww <= 0.0 or hh <= 0.0:
                continue

            boxes_xywh.append([float(x1), float(y1), ww, hh])
            scores.append(conf)
            class_ids.append(class_id)

        if not boxes_xywh:
            return detections

        boxes_xywh = np.array(boxes_xywh, dtype=np.float32)
        scores = np.array(scores, dtype=np.float32)
        class_ids = np.array(class_ids, dtype=np.int32)

        for cls in np.unique(class_ids):
            cls_mask = class_ids == cls
            cls_boxes = boxes_xywh[cls_mask].tolist()
            cls_scores = scores[cls_mask].tolist()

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
    
    def postprocess_yolo_nas(self, outputs, meta, conf_threshold=0.001, iou_threshold=0.6):
        boxes = outputs[0][0]  # (8400,4) xyxy
        scores_all = outputs[1][0]  # (8400,80)

        cls = np.argmax(scores_all, axis=1).astype(np.int32)
        conf = scores_all[np.arange(scores_all.shape[0]), cls].astype(np.float32)

        keep = conf >= conf_threshold
        boxes = boxes[keep]
        cls = cls[keep]
        conf = conf[keep]
        if boxes.shape[0] == 0:
            return []

        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        # Undo letterbox on xyxy first
        scaled = [self._scale_xyxy_back(float(a), float(b), float(c), float(d), meta) for a, b, c, d in zip(x1, y1, x2, y2)]
        scaled = np.array(scaled, dtype=np.float32)
        x1, y1, x2, y2 = scaled[:, 0], scaled[:, 1], scaled[:, 2], scaled[:, 3]
        w = (x2 - x1).astype(np.float32)
        h = (y2 - y1).astype(np.float32)
        x = x1.astype(np.float32)
        y = y1.astype(np.float32)

        dets = []
        for c in np.unique(cls):
            m = cls == c
            cls_boxes = np.stack([x[m], y[m], w[m], h[m]], axis=1).tolist()
            cls_scores = conf[m].tolist()
            indices = cv2.dnn.NMSBoxes(cls_boxes, cls_scores, conf_threshold, iou_threshold)
            if len(indices) == 0:
                continue
            indices = np.array(indices).reshape(-1).tolist()
            for idx in indices:
                coco_cat = COCO80_TO_91[int(c)] if 0 <= int(c) < len(COCO80_TO_91) else int(c) + 1
                xx, yy, ww, hh = cls_boxes[idx]
                dets.append({'bbox': [float(xx), float(yy), float(ww), float(hh)], 'score': float(cls_scores[idx]), 'category_id': int(coco_cat)})

        return dets

    def postprocess_vitdet(self, outputs, meta, conf_threshold=0.001):
        # Outputs: boxes [1,N,4] xyxy, scores [1,N], classes [1,N]
        boxes = outputs[0]
        scores = outputs[1]
        classes = outputs[2]

        if boxes.ndim != 3 or boxes.shape[-1] != 4:
            return []
        if scores.ndim != 2 or classes.ndim != 2:
            return []

        b = boxes[0].astype(np.float32)
        s = scores[0].astype(np.float32)
        c = classes[0].astype(np.int32)
        if b.shape[0] == 0:
            return []

        keep = s >= conf_threshold
        b = b[keep]
        s = s[keep]
        c = c[keep]
        if b.shape[0] == 0:
            return []

        dets = []
        for i in range(b.shape[0]):
            x1, y1, x2, y2 = [float(v) for v in b[i]]

            # If we resized without letterbox, scale back with separate x/y factors.
            if 'scale_x' in meta and 'scale_y' in meta:
                sx = float(meta['scale_x'])
                sy = float(meta['scale_y'])
                x1 *= sx
                x2 *= sx
                y1 *= sy
                y2 *= sy
                x1 = max(0.0, min(x1, meta['orig_w'] - 1.0))
                x2 = max(0.0, min(x2, meta['orig_w'] - 1.0))
                y1 = max(0.0, min(y1, meta['orig_h'] - 1.0))
                y2 = max(0.0, min(y2, meta['orig_h'] - 1.0))
            else:
                x1, y1, x2, y2 = self._scale_xyxy_back(x1, y1, x2, y2, meta)
            w = float(x2 - x1)
            h = float(y2 - y1)
            if w <= 0.0 or h <= 0.0:
                continue
            cls = int(c[i])
            coco_cat = COCO80_TO_91[cls] if 0 <= cls < len(COCO80_TO_91) else cls + 1
            dets.append({'bbox': [float(x1), float(y1), w, h], 'score': float(s[i]), 'category_id': int(coco_cat)})

        return dets

    def postprocess_rtdetr(self, outputs, meta, conf_threshold=0.001, iou_threshold=0.6):
        # Output: [1, 300, 84] = 4 bbox + 80 class scores (no explicit objectness)
        out = outputs[0]
        if out.ndim != 3 or out.shape[1] != 300 or out.shape[2] < 84:
            return []

        pred = out[0]  # (300,84)
        boxes = pred[:, :4].astype(np.float32)
        cls_scores = pred[:, 4:84].astype(np.float32)

        cls = np.argmax(cls_scores, axis=1).astype(np.int32)
        conf = cls_scores[np.arange(cls_scores.shape[0]), cls].astype(np.float32)

        keep = conf >= conf_threshold
        boxes = boxes[keep]
        cls = cls[keep]
        conf = conf[keep]
        if boxes.shape[0] == 0:
            return []

        # RT-DETR OpenVINO export uses normalized xyxy in [0,1]
        x1 = boxes[:, 0] * float(self.input_size[0])
        y1 = boxes[:, 1] * float(self.input_size[1])
        x2 = boxes[:, 2] * float(self.input_size[0])
        y2 = boxes[:, 3] * float(self.input_size[1])

        # Undo letterbox
        scaled = [self._scale_xyxy_back(float(a), float(b), float(c), float(d), meta) for a, b, c, d in zip(x1, y1, x2, y2)]
        scaled = np.array(scaled, dtype=np.float32)
        x1, y1, x2, y2 = scaled[:, 0], scaled[:, 1], scaled[:, 2], scaled[:, 3]
        w = (x2 - x1).astype(np.float32)
        h = (y2 - y1).astype(np.float32)

        dets = []
        for c in np.unique(cls):
            m = cls == c
            cls_boxes = np.stack([x1[m], y1[m], w[m], h[m]], axis=1).tolist()
            cls_scores = conf[m].tolist()
            indices = cv2.dnn.NMSBoxes(cls_boxes, cls_scores, conf_threshold, iou_threshold)
            if len(indices) == 0:
                continue
            indices = np.array(indices).reshape(-1).tolist()
            for idx in indices:
                coco_cat = COCO80_TO_91[int(c)] if 0 <= int(c) < len(COCO80_TO_91) else int(c) + 1
                xx, yy, ww, hh = cls_boxes[idx]
                dets.append({'bbox': [float(xx), float(yy), float(ww), float(hh)], 'score': float(cls_scores[idx]), 'category_id': int(coco_cat)})

        return dets

    def predict(self, image):
        """Run inference on image."""
        # Preprocess
        input_data, meta = self.preprocess(image)
        
        # Inference using infer_request
        self.infer_request.infer({self.input_layer.any_name: input_data})

        num_outs = len(self.compiled_model.outputs)
        outputs = [self.infer_request.get_output_tensor(i).data for i in range(num_outs)]

        # ViTDet: boxes/scores/classes
        if len(outputs) == 3:
            return self.postprocess_vitdet(outputs, meta, conf_threshold=self.conf_threshold)

        # RT-DETR: [1,300,84]
        if len(outputs) == 1 and outputs[0].ndim == 3 and outputs[0].shape[1] == 300 and outputs[0].shape[2] >= 84:
            return self.postprocess_rtdetr(outputs, meta, conf_threshold=self.conf_threshold, iou_threshold=self.iou_threshold)

        # YOLO family: [1,84,8400] or [1,8400,84]
        if len(outputs) == 1 and outputs[0].ndim == 3 and (
            (outputs[0].shape[1] in (84, 85) and outputs[0].shape[2] == 8400) or (outputs[0].shape[2] in (84, 85) and outputs[0].shape[1] == 8400)
        ):
            return self.postprocess_yolo(outputs, meta, conf_threshold=self.conf_threshold, iou_threshold=self.iou_threshold)

        # YOLO-NAS OpenVINO export: boxes (1,8400,4) and scores (1,8400,80)
        if len(outputs) == 2 and outputs[0].ndim == 3 and outputs[1].ndim == 3 and outputs[0].shape[-1] == 4 and outputs[1].shape[-1] == 80:
            return self.postprocess_yolo_nas(outputs, meta, conf_threshold=self.conf_threshold, iou_threshold=self.iou_threshold)

        # Unknown output layout
        return []


def evaluate_openvino_model(model_path, dataset, model_name, input_size=(640, 640)):
    """Evaluate an OpenVINO model on the dataset."""
    print(f"\n  Loading OpenVINO model from {model_path}...")

    # RT-DETR: use Ultralytics runtime for correct decoding/NMS
    if model_name.startswith("rtdetr"):
        if not ULTRALYTICS_AVAILABLE:
            raise ImportError("ultralytics is required for RT-DETR evaluation")

        model_dir = str(Path(model_path).parent)
        rtdetr = RTDETR(model_dir)
        print(f"    Using Ultralytics RTDETR backend from {model_dir}")

        results = []
        print(f"  Running evaluation on {len(dataset)} images...")
        for sample in tqdm(dataset.samples, desc="Evaluating"):
            image_id = sample['image_id']
            image_path = sample['image_path']

            image = cv2.imread(image_path)
            if image is None:
                continue

            preds = rtdetr.predict(image, imgsz=input_size[0], conf=0.001, iou=0.45, verbose=False)
            if not preds:
                continue

            boxes = preds[0].boxes
            if boxes is None or len(boxes) == 0:
                continue

            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)

            for i in range(len(xyxy)):
                cls = int(cls_ids[i])
                coco_cat = COCO80_TO_91[cls] if 0 <= cls < len(COCO80_TO_91) else cls + 1
                x1, y1, x2, y2 = xyxy[i]
                results.append({
                    'image_id': int(image_id),
                    'category_id': int(coco_cat),
                    'bbox': [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    'score': float(confs[i]),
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

        return {
            'map_50_95': float(coco_eval.stats[0]),
            'map_50': float(coco_eval.stats[1]),
            'precision': float(coco_eval.stats[0]),
            'recall': float(coco_eval.stats[8])
        }

    detector = OpenVINODetector(model_path, input_size=input_size)
    
    print(f"  Running evaluation on {len(dataset)} images...")
    results = []
    
    for sample in tqdm(dataset.samples, desc="Evaluating"):
        image_id = sample['image_id']
        image_path = sample['image_path']
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            continue
        
        # Run detection
        detections = detector.predict(image)
        
        # Convert to COCO format
        for det in detections:
            results.append({
                'image_id': image_id,
                'category_id': det['category_id'],
                'bbox': det['bbox'],
                'score': det['score']
            })
    
    # Evaluate using COCO metrics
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
    # Evaluate only on the subset of images we predicted on (important when using --limit)
    coco_eval.params.imgIds = sorted({r['image_id'] for r in results})
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    
    metrics = {
        'map_50_95': float(coco_eval.stats[0]),
        'map_50': float(coco_eval.stats[1]),
        'precision': float(coco_eval.stats[0]),  # Using mAP as proxy
        'recall': float(coco_eval.stats[8])
    }
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Benchmark OpenVINO INT8 models accuracy')
    parser.add_argument('--dataset-root', type=str, default='datasets/coco_val', help='COCO dataset root')
    parser.add_argument('--annotation-file', type=str, default='annotations/instances_val2017.json')
    parser.add_argument('--images-dir', type=str, default='val2017')
    parser.add_argument('--limit', type=int, default=2000, help='Limit number of images')
    parser.add_argument('--output', type=str, default='results_openvino_int8_accuracy.json')
    parser.add_argument(
        '--models',
        type=str,
        default='',
        help='Optional model filter (comma-separated names). Example: rtdetr_l_int8,vitdet_b_int8'
    )
    args = parser.parse_args()
    
    # Load dataset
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
    
    # Define OpenVINO INT8 models to test
    models = [
        ("yolov8s_int8", "weights/pqt_models/yolov8s/yolov8s_int8_openvino_model/yolov8s.xml", (640, 640)),
        ("yolo12s_int8", "weights/pqt_models/yolo12s/yolo11s_int8_openvino_model/yolo11s.xml", (640, 640)),
        ("yolo_nas_s_int8", "weights/pqt_models/yolo_nas_s/yolo_nas_s_openvino.xml", (640, 640)),
        ("rtdetr_l_int8", "weights/pqt_models/rtdetr_l/rtdetr-l_int8_openvino_model/rtdetr-l.xml", (640, 640)),
        ("vitdet_b_int8", "weights/pqt_models/vitdet_b/vitdet_b_int8_openvino_model/vitdet_b_openvino.xml", (512, 512)),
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
                "timestamp": datetime.now().isoformat()
            }
            continue
        
        try:
            metrics = evaluate_openvino_model(full_path, dataset, model_name, input_size)
            metrics['resolution'] = f"{input_size[0]}x{input_size[1]}"
            metrics['timestamp'] = datetime.now().isoformat()
            metrics['model_type'] = 'openvino_int8'
            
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
