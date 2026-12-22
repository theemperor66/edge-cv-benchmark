"""
YOLO detector wrapper (YOLOv5/v8 via Ultralytics).
"""

from typing import List, Optional, Any
import numpy as np
import cv2

from .base import BaseDetector, Detection, COCO_CLASSES


class YOLODetector(BaseDetector):
    """
    YOLO object detector using Ultralytics library.
    Supports YOLOv5 and YOLOv8 models.
    """
    
    def __init__(
        self,
        model_name: str = "yolov8n",
        variant: str = "fp32",
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45
    ):
        super().__init__(model_name, variant)
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.class_names = COCO_CLASSES
    
    def load(self, weights_path: Optional[str] = None) -> None:
        """
        Load YOLO model.
        
        Args:
            weights_path: Path to .pt weights or model name (e.g., 'yolov8n.pt').
                         If None, uses self.model_name.
        """
        import os
        from ultralytics import YOLO
        
        if weights_path is None:
            # Use model name as weights path (Ultralytics will download if needed)
            if not self.model_name.endswith('.pt'):
                weights_path = f"{self.model_name}.pt"
            else:
                weights_path = self.model_name
        
        # Handle quantization variants
        if self.variant == "int8":
            # Check for pre-quantized ONNX model first
            # We generated yolov5nu_int8.onnx for yolov5n, and yolov8n_int8.onnx for yolov8n
            
            candidates = [
                weights_path.replace(".pt", "_int8.onnx"),
                f"{self.model_name}_int8.onnx"
            ]
            
            # Special case for YOLOv5n which uses yolov5nu for better export
            if "yolov5n" in self.model_name:
                candidates.append("yolov5nu_int8.onnx")
                
            found_quantized = False
            for candidate in candidates:
                if os.path.exists(candidate):
                    print(f"Loading pre-quantized INT8 model: {candidate}")
                    self.model = YOLO(candidate, task='detect')
                    found_quantized = True
                    break
            
            if not found_quantized:
                print(f"Pre-quantized INT8 model not found (checked {candidates}). Loading FP32 and attempting export...")
                self.model = YOLO(weights_path)
                self._export_quantized()
        else:
            self.model = YOLO(weights_path)
        
        self.is_loaded = True
    
    def _export_quantized(self) -> None:
        """Export model to quantized TFLite format and reload."""
        try:
            print(f"Exporting {self.model_name} to TFLite INT8...")
            # Export to TFLite with INT8 quantization
            # This uses coco128.yaml for calibration by default
            # format='tflite', int8=True
            from ultralytics import YOLO
            
            # export() returns the path to the exported model file
            path = self.model.export(format='tflite', int8=True, data='coco128.yaml', verbose=True)
            print(f"Exported quantized model to: {path}")
            
            # Reload the quantized model
            # Ultralytics YOLO class can load TFLite models directly
            self.model = YOLO(path, task='detect')
            print(f"Reloaded quantized model from {path}")
            
        except Exception as e:
            print(f"Quantization export failed: {e}")
            raise
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for YOLO.
        Pass-through: Ultralytics handles preprocessing (letterboxing, normalization).
        """
        return image
    
    def predict(self, image: np.ndarray) -> List[Detection]:
        """
        Run YOLO inference on a single image.
        
        Args:
            image: Input image (H, W, C) in BGR format.
        
        Returns:
            List of Detection objects.
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")
        
        # Preprocess
        processed = self.preprocess(image)
        
        # Run inference
        results = self.model.predict(
            processed,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            verbose=False,
            imgsz=self.input_size[0]  # Ultralytics expects single int for square, or tuple
        )
        
        # Parse results
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            
            for i in range(len(boxes)):
                # Get box coordinates (xyxy format)
                xyxy = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu().numpy())
                cls_id = int(boxes.cls[i].cpu().numpy())
                
                # Get class name
                cls_name = self.class_names[cls_id] if cls_id < len(self.class_names) else f"class_{cls_id}"
                
                detections.append(Detection(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                    bbox=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]))
                ))
        
        return detections
    
    def predict_batch(self, images: List[np.ndarray]) -> List[List[Detection]]:
        """
        Batch inference (Ultralytics supports native batching).
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")
        
        # Preprocess all images
        processed = [self.preprocess(img) for img in images]
        
        # Batch inference
        results = self.model.predict(
            processed,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            verbose=False,
            imgsz=self.input_size[0]
        )
        
        # Parse results for each image
        all_detections = []
        for result in results:
            detections = []
            boxes = result.boxes
            if boxes is not None:
                for i in range(len(boxes)):
                    xyxy = boxes.xyxy[i].cpu().numpy()
                    conf = float(boxes.conf[i].cpu().numpy())
                    cls_id = int(boxes.cls[i].cpu().numpy())
                    cls_name = self.class_names[cls_id] if cls_id < len(self.class_names) else f"class_{cls_id}"
                    
                    detections.append(Detection(
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=conf,
                        bbox=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]))
                    ))
            all_detections.append(detections)
        
        return all_detections


class YOLOv5Detector(YOLODetector):
    """YOLOv5 specific detector."""
    
    def __init__(self, variant: str = "fp32", size: str = "n"):
        model_name = f"yolov5{size}"
        super().__init__(model_name=model_name, variant=variant)


class YOLOv8Detector(YOLODetector):
    """YOLOv8 specific detector."""
    
    def __init__(self, variant: str = "fp32", size: str = "n"):
        model_name = f"yolov8{size}"
        super().__init__(model_name=model_name, variant=variant)
