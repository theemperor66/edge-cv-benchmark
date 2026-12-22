"""
LiteRT (TFLite) detector wrapper using ai-edge-litert.
"""

import numpy as np
import cv2
import time
from typing import List, Tuple, Optional, Any, Union

from .base import BaseDetector, Detection, COCO_CLASSES, letterbox_image

try:
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
    LITERT_AVAILABLE = True
except ImportError:
    LITERT_AVAILABLE = False


class LiteRTDetector(BaseDetector):
    """
    Detector using ai-edge-litert (formerly TensorFlow Lite) runtime.
    Robustly handles XNNPACK errors and INT8/Float models.
    """

    def __init__(
        self,
        model_name: str,
        variant: str = "int8",
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        num_threads: int = 4,
        disable_default_delegates: bool = False
    ):
        super().__init__(model_name, variant)
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.num_threads = num_threads
        self.disable_default_delegates = disable_default_delegates
        self.class_names = COCO_CLASSES
        self.interpreter = None
        self.input_details = None
        self.output_details = None

    def load(self, weights_path: Optional[str] = None) -> None:
        """
        Load the TFLite model.
        
        Args:
            weights_path: Path to .tflite file. If None, uses self.model_name.
        """
        if not LITERT_AVAILABLE:
            raise ImportError("ai-edge-litert is not installed. Please pip install ai-edge-litert.")

        import os
        
        # Determine model path
        candidates = []
        if weights_path:
            candidates.append(weights_path)
        
        # Add candidate paths based on model name and variant
        base_name = self.model_name
        if base_name.endswith('.tflite'):
             candidates.append(base_name)
             base_name = base_name.replace('.tflite', '')
        
        # Common patterns
        # 1. Direct name
        candidates.append(f"{base_name}.tflite")
        # 2. With variant suffix
        if self.variant and self.variant not in base_name:
            candidates.append(f"{base_name}_{self.variant}.tflite")
        
        # 3. In int8_models/ directory
        candidates.append(f"int8_models/{base_name}.tflite")
        if self.variant and self.variant not in base_name:
            candidates.append(f"int8_models/{base_name}_{self.variant}.tflite")
            
        # 4. In models/ directory
        candidates.append(f"models/{base_name}.tflite")
        
        model_path = None
        for c in candidates:
            if os.path.exists(c):
                model_path = c
                break
        
        # If not found locally, maybe it's an absolute path on the target machine (if running remotely logic... 
        # but here we are running code. If the file doesn't exist os.path.exists is false.
        # However, if we simply pass the first candidate if none exist, LiteRT might throw a better error.
        if model_path is None:
            if weights_path:
                model_path = weights_path
            else:
                # Fallback to the most likely candidate for error reporting
                model_path = candidates[-2] if len(candidates) > 2 else f"{self.model_name}.tflite"
                print(f"WARNING: Model file not found. Checked: {candidates}. Trying {model_path}")

        # Strategy to load interpreter robustly
        tried = []

        def make(op_resolver_type: OpResolverType):
            return Interpreter(
                model_path=str(model_path),
                num_threads=self.num_threads,
                experimental_op_resolver_type=op_resolver_type,
            )

        if self.disable_default_delegates:
            op_types = [
                OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
                OpResolverType.BUILTIN_REF,
            ]
        else:
            op_types = [
                OpResolverType.AUTO,
                OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
                OpResolverType.BUILTIN_REF,
            ]

        last_err = None
        for op_t in op_types:
            tried.append(op_t.name)
            try:
                self.interpreter = make(op_t)
                self.interpreter.allocate_tensors()
                print(f"Loaded {model_path} with OpResolverType.{op_t.name}")
                last_err = None
                break
            except RuntimeError as e:
                last_err = e
                msg = str(e)
                # If it's not XNNPACK-related and we were in AUTO,
                # still allow trying other configs.
                if "XNNPACK" not in msg and "TfLiteXNNPackDelegate" not in msg:
                    pass

        if last_err is not None:
            raise RuntimeError(
                f"Failed to load model {model_path}. Tried: {tried}. Last error: {last_err}"
            )

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        # Infer input size from model
        h, w = self.input_details[0]['shape'][1:3]
        self.input_size = (w, h)
        
        self.is_loaded = True

    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        Preprocess image: letterbox -> normalize -> quantize (if needed).
        Returns:
            input_tensor: Ready for interpreter.
            meta: Metadata for postprocessing (scale, padding).
        """
        img_lb, r, (pad_x, pad_y) = letterbox_image(image, self.input_size)
        img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)

        in_dtype = self.input_details[0]["dtype"]
        in_scale, in_zero = self.input_details[0]["quantization"]

        # Handle input types
        if in_dtype == np.float32:
            # Assuming model expects [0, 1] float
            inp = img_rgb.astype(np.float32) / 255.0
        else:
            # Quantized input
            f = img_rgb.astype(np.float32) / 255.0
            if in_scale > 0:
                q = (f / float(in_scale) + float(in_zero)).round()
                # Clip to dtype range
                q = np.clip(q, np.iinfo(in_dtype).min, np.iinfo(in_dtype).max)
                inp = q.astype(in_dtype)
            else:
                # Fallback if no quantization info (unlikely for int8 models)
                inp = f.astype(in_dtype)

        inp = np.expand_dims(inp, axis=0)

        meta = {
            "r": r,
            "pad_x": pad_x,
            "pad_y": pad_y,
            "orig_w": image.shape[1],
            "orig_h": image.shape[0],
        }
        return inp, meta

    def predict(self, image: np.ndarray) -> List[Detection]:
        if not self.is_loaded:
            raise RuntimeError("Model not loaded.")

        input_data, meta = self.preprocess(image)
        
        self.interpreter.set_tensor(self.input_details[0]["index"], input_data)
        self.interpreter.invoke()

        outputs = []
        for od in self.output_details:
            out = self.interpreter.get_tensor(od["index"])
            out_scale, out_zero = od["quantization"]
            # Dequantize output if needed
            if out_scale > 0:
                out = (out.astype(np.float32) - float(out_zero)) * float(out_scale)
            outputs.append(out)

        # Post-process (YOLO specific logic usually)
        return self._postprocess_yolo(outputs, meta)

    def _postprocess_yolo(self, outputs: List[np.ndarray], meta: dict) -> List[Detection]:
        # Handle different YOLO export formats
        # 1. Single output: [1, 84, 8400] or [1, 8400, 84]
        # 2. Two outputs: boxes and scores
        
        boxes = None
        scores = None
        
        if len(outputs) == 1:
            out = outputs[0]
            if out.ndim == 3 and out.shape[1] < out.shape[2]:
                out = np.transpose(out, (0, 2, 1))  # [1, 84, 8400] -> [1, 8400, 84]
            preds = out[0]
            boxes = preds[:, :4]
            scores = preds[:, 4:]
        elif len(outputs) == 2:
            # Heuristic to identify boxes vs scores
            p1 = outputs[0]
            p2 = outputs[1]
            
            # Remove batch dim if present
            if p1.ndim == 3: p1 = p1[0]
            if p2.ndim == 3: p2 = p2[0]
            
            # Transpose if needed
            if p1.shape[-1] != 4 and p1.shape[0] == 4: p1 = p1.T
            if p2.shape[-1] != 4 and p2.shape[0] == 4: p2 = p2.T
            
            if p1.shape[-1] == 4:
                boxes = p1
                scores = p2
            else:
                boxes = p2
                scores = p1
        
        if boxes is None or scores is None:
            return []

        # Sigmoid if scores are raw logits
        if scores.max() > 1.0 or scores.min() < 0.0:
             scores = 1.0 / (1.0 + np.exp(-scores))

        # Filter by confidence
        class_ids = np.argmax(scores, axis=1)
        max_scores = np.max(scores, axis=1)
        mask = max_scores >= self.confidence_threshold
        
        boxes = boxes[mask]
        max_scores = max_scores[mask]
        class_ids = class_ids[mask]

        if len(boxes) == 0:
            return []

        # Decode boxes (cx, cy, w, h) -> (x1, y1, x2, y2)
        # Assuming format is cx, cy, w, h relative to 640x640 input
        # NOTE: Some exports might be different, but this is standard YOLOv8/v5/v12
        
        # Check if boxes are normalized [0,1] or pixels [0, img_size]
        # If max value is small (<2.0), likely normalized
        is_normalized = boxes.max() <= 2.0
        
        img_w, img_h = self.input_size
        
        if is_normalized:
            boxes[:, 0] *= img_w
            boxes[:, 1] *= img_h
            boxes[:, 2] *= img_w
            boxes[:, 3] *= img_h

        # Convert cx,cy,w,h to x1,y1,x2,y2
        cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = cx - w/2
        y1 = cy - h/2
        x2 = cx + w/2
        y2 = cy + h/2
        
        # Scale back to original image
        # x1, y1, x2, y2 = scale_coords(x1, y1, x2, y2, meta)
        # Using the logic from letterbox_image reverse
        
        pad_x, pad_y = meta['pad_x'], meta['pad_y']
        r = meta['r']
        
        x1 = (x1 - pad_x) / r
        y1 = (y1 - pad_y) / r
        x2 = (x2 - pad_x) / r
        y2 = (y2 - pad_y) / r
        
        # Clip to original dimensions
        orig_w, orig_h = meta['orig_w'], meta['orig_h']
        x1 = np.clip(x1, 0, orig_w)
        y1 = np.clip(y1, 0, orig_h)
        x2 = np.clip(x2, 0, orig_w)
        y2 = np.clip(y2, 0, orig_h)
        
        # NMS
        # cv2.dnn.NMSBoxes expects (x, y, w, h)
        boxes_xywh = []
        for i in range(len(x1)):
            boxes_xywh.append([x1[i], y1[i], x2[i]-x1[i], y2[i]-y1[i]])
        
        indices = cv2.dnn.NMSBoxes(
            boxes_xywh, 
            max_scores.tolist(), 
            self.confidence_threshold, 
            self.iou_threshold
        )
        
        detections = []
        if len(indices) > 0:
            indices = np.array(indices).flatten()
            for idx in indices:
                cid = int(class_ids[idx])
                cls_name = self.class_names[cid] if cid < len(self.class_names) else str(cid)
                detections.append(Detection(
                    class_id=cid,
                    class_name=cls_name,
                    confidence=float(max_scores[idx]),
                    bbox=(float(x1[idx]), float(y1[idx]), float(x2[idx]), float(y2[idx]))
                ))
        
        return detections
