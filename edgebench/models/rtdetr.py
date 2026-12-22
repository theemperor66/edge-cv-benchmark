"""
RT-DETR detector wrapper (via Ultralytics).

RT-DETR is a hybrid architecture:
- CNN backbone (ResNet-18/50/101) for feature extraction
- Transformer encoder-decoder for detection

This provides real-time DETR performance with CNN+Transformer hybrid design.
"""

from typing import List, Optional, Any
import numpy as np

from .base import BaseDetector, Detection, COCO_CLASSES


class RTDETRDetector(BaseDetector):
    """
    RT-DETR object detector using Ultralytics library.
    
    Hybrid architecture: CNN backbone + Transformer encoder-decoder.
    Available variants: rtdetr-l (large), rtdetr-x (extra-large)
    """
    
    def __init__(
        self,
        variant: str = "fp32",
        size: str = "l",  # 'l' for large, 'x' for extra-large
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45
    ):
        model_name = f"rtdetr-{size}"
        super().__init__(model_name, variant)
        self.size = size
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.class_names = COCO_CLASSES
    
    def load(self, weights_path: Optional[str] = None) -> None:
        """
        Load RT-DETR model.
        
        Args:
            weights_path: Path to .pt weights or model name.
                         If None, uses default pretrained weights.
        """
        import os
        from ultralytics import RTDETR
        
        if weights_path is None:
            weights_path = f"rtdetr-{self.size}.pt"
        
        # Handle quantization variants
        if self.variant == "int8":
            candidates = [
                weights_path.replace(".pt", "_int8.onnx"),
                f"rtdetr-{self.size}_int8.onnx"
            ]
            
            found_quantized = False
            for candidate in candidates:
                if os.path.exists(candidate):
                    print(f"Loading pre-quantized INT8 model: {candidate}")
                    self.model = RTDETR(candidate)
                    found_quantized = True
                    break
            
            if not found_quantized:
                print(f"Pre-quantized INT8 model not found. Loading FP32...")
                self.model = RTDETR(weights_path)
        else:
            self.model = RTDETR(weights_path)
        
        self.is_loaded = True
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for RT-DETR input.
        Ultralytics handles preprocessing internally.
        """
        return image
    
    def predict(self, image: np.ndarray) -> List[Detection]:
        """
        Run inference on a single image.
        
        Args:
            image: Input image as numpy array (H, W, C) in BGR format.
        
        Returns:
            List of Detection objects.
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")
        
        # Run inference
        results = self.model(
            image,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            imgsz=self.input_size[0],  # Ultralytics expects single int or tuple
            verbose=False
        )
        
        detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue
            
            # Extract detection data
            xyxy = boxes.xyxy.cpu().numpy()  # Bounding boxes
            confs = boxes.conf.cpu().numpy()  # Confidence scores
            cls_ids = boxes.cls.cpu().numpy().astype(int)  # Class IDs
            
            for i in range(len(xyxy)):
                class_id = cls_ids[i]
                class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"class_{class_id}"
                
                detection = Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=float(confs[i]),
                    bbox=tuple(xyxy[i].tolist())
                )
                detections.append(detection)
        
        return detections
    
    def get_info(self) -> dict:
        """Get model information."""
        info = super().get_info()
        info.update({
            'architecture': 'hybrid',
            'backbone': 'CNN (ResNet)',
            'head': 'Transformer encoder-decoder',
            'size': self.size,
        })
        return info
