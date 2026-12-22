"""
DETR (DEtection TRansformer) detector using HuggingFace transformers.
Provides a transformer-based detection comparison point.
"""

from typing import List, Optional
import numpy as np
import cv2
import torch

try:
    from transformers import DetrImageProcessor, DetrForObjectDetection
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

from .base import BaseDetector, Detection, COCO_CLASSES


class DETRDetector(BaseDetector):
    """
    DETR detector using facebook/detr-resnet-50.
    Transformer-based end-to-end object detection.
    """
    
    def __init__(
        self,
        model_name: str = "detr",
        variant: str = "fp32",
        confidence_threshold: float = 0.5
    ):
        super().__init__(model_name, variant)
        self.confidence_threshold = confidence_threshold
        self.class_names = COCO_CLASSES
        self.device = torch.device('cpu')
        self.processor = None
        
        # DETR uses COCO 91-class indexing (1-90, no 0)
        # Map to contiguous 0-79 indices
        self.coco91_to_80 = {
            1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8, 10: 9, 
            11: 10, 13: 11, 14: 12, 15: 13, 16: 14, 17: 15, 18: 16, 19: 17, 20: 18, 
            21: 19, 22: 20, 23: 21, 24: 22, 25: 23, 27: 24, 28: 25, 31: 26, 32: 27, 
            33: 28, 34: 29, 35: 30, 36: 31, 37: 32, 38: 33, 39: 34, 40: 35, 41: 36, 
            42: 37, 43: 38, 44: 39, 46: 40, 47: 41, 48: 42, 49: 43, 50: 44, 51: 45, 
            52: 46, 53: 47, 54: 48, 55: 49, 56: 50, 57: 51, 58: 52, 59: 53, 60: 54, 
            61: 55, 62: 56, 63: 57, 64: 58, 65: 59, 67: 60, 70: 61, 72: 62, 73: 63, 
            74: 64, 75: 65, 76: 66, 77: 67, 78: 68, 79: 69, 80: 70, 81: 71, 82: 72, 
            84: 73, 85: 74, 86: 75, 87: 76, 88: 77, 89: 78, 90: 79
        }
        
    def load(self, weights_path: Optional[str] = None) -> None:
        """Load DETR model from HuggingFace."""
        if not HAS_TRANSFORMERS:
            raise ImportError("transformers library required for DETR. Install with: pip install transformers")
        
        model_id = "facebook/detr-resnet-50"
        
        self.processor = DetrImageProcessor.from_pretrained(model_id)
        self.model = DetrForObjectDetection.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()
        
        self.is_loaded = True
        print(f"Loaded DETR (facebook/detr-resnet-50)")
    
    def preprocess(self, image: np.ndarray):
        """
        Preprocess image for DETR.
        
        Args:
            image: Input image (H, W, C) in BGR format.
        
        Returns:
            Processor output ready for model.
        """
        # Convert BGR to RGB
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image
        
        # Use HuggingFace processor (handles resizing, normalization)
        inputs = self.processor(images=image_rgb, return_tensors="pt")
        return {k: v.to(self.device) for k, v in inputs.items()}
    
    def predict(self, image: np.ndarray) -> List[Detection]:
        """
        Run DETR inference.
        
        Args:
            image: Input image (H, W, C) in BGR format.
        
        Returns:
            List of Detection objects.
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")
        
        orig_h, orig_w = image.shape[:2]
        inputs = self.preprocess(image)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Post-process
        target_sizes = torch.tensor([[orig_h, orig_w]])
        results = self.processor.post_process_object_detection(
            outputs, 
            target_sizes=target_sizes, 
            threshold=self.confidence_threshold
        )[0]
        
        detections = []
        boxes = results['boxes'].cpu().numpy()
        scores = results['scores'].cpu().numpy()
        labels = results['labels'].cpu().numpy()
        
        for i in range(len(boxes)):
            class_id_91 = int(labels[i])
            
            # Map COCO 91-class to 80-class
            if class_id_91 in self.coco91_to_80:
                class_id = self.coco91_to_80[class_id_91]
                x1, y1, x2, y2 = boxes[i]
                
                detections.append(Detection(
                    class_id=class_id,
                    class_name=self.class_names[class_id],
                    confidence=float(scores[i]),
                    bbox=(float(x1), float(y1), float(x2), float(y2))
                ))
        
        return detections
    
    def predict_batch(self, images: List[np.ndarray]) -> List[List[Detection]]:
        """Batch inference - process one at a time for simplicity."""
        return [self.predict(img) for img in images]
