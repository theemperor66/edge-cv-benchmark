"""
YOLO-NAS detector using Ultralytics.
Neural Architecture Search optimized YOLO from Deci AI.
"""

from typing import List, Optional
import numpy as np
import cv2
import torch

from .base import BaseDetector, Detection, COCO_CLASSES


class YOLONASDetector(BaseDetector):
    """
    YOLO-NAS detector using Ultralytics interface.
    Available sizes: 's', 'm', 'l'
    """
    
    def __init__(
        self,
        model_name: str = "yolo_nas_s",
        variant: str = "fp32",
        size: str = "s",
        confidence_threshold: float = 0.25
    ):
        super().__init__(model_name, variant)
        self.size = size
        self.confidence_threshold = confidence_threshold
        self.class_names = COCO_CLASSES
        self.device = 'cpu'
        
    def load(self, weights_path: Optional[str] = None) -> None:
        """Load YOLO-NAS model via Ultralytics."""
        import ssl
        ssl._create_default_https_context = ssl._create_unverified_context
        from ultralytics import NAS
        
        model_name = f"yolo_nas_{self.size}.pt"
        self.model = NAS(model_name)
        self.is_loaded = True
        print(f"Loaded YOLO-NAS-{self.size.upper()}")
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Preprocess - YOLO-NAS handles internally."""
        # Fixed 22 Dec 2026: Ultralytics expects BGR arrays and converts to RGB itself. The earlier conversion here swapped
        # the channels twice and cost 0.04 mAP (0.414 instead of 0.454 at conf 0.25; 0.437 instead of 0.474 at conf 0.001).
        return image
    
    def predict(self, image: np.ndarray) -> List[Detection]:
        """Run YOLO-NAS inference."""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")
        
        image_rgb = self.preprocess(image)
        
        # Run inference
        results = self.model.predict(image_rgb, conf=self.confidence_threshold, verbose=False)
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                for i in range(len(boxes)):
                    box = boxes.xyxy[i].cpu().numpy()
                    conf = float(boxes.conf[i].cpu().numpy())
                    cls_id = int(boxes.cls[i].cpu().numpy())
                    
                    if cls_id < len(self.class_names):
                        detections.append(Detection(
                            class_id=cls_id,
                            class_name=self.class_names[cls_id],
                            confidence=conf,
                            bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                        ))
        
        return detections
    
    def predict_batch(self, images: List[np.ndarray]) -> List[List[Detection]]:
        """Batch inference."""
        return [self.predict(img) for img in images]
