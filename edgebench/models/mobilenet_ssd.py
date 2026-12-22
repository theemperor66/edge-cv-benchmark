"""
MobileNetV3 + SSD detector wrapper.
"""

from typing import List, Optional, Any, Tuple
import numpy as np
import cv2
import torch
import torchvision
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights
)

from .base import BaseDetector, Detection, COCO_CLASSES, letterbox_image


class MobileNetSSDDetector(BaseDetector):
    """
    MobileNetV3 + SSDLite detector using torchvision.
    Lightweight classical detection pipeline.
    """
    
    def __init__(
        self,
        model_name: str = "mobilenetv3_ssd",
        variant: str = "fp32",
        confidence_threshold: float = 0.25
    ):
        super().__init__(model_name, variant)
        self.confidence_threshold = confidence_threshold
        self.class_names = COCO_CLASSES  # We will map to 80 classes
        self.device = torch.device('cpu')  # Pi 5 uses CPU
        
        # COCO 91 to 80 mapping
        # Torchvision models are trained on 91 classes (including gaps)
        # We need to map these to our contiguous 0-79 indices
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
        
        # Normalization parameters
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
    
    def load(self, weights_path: Optional[str] = None) -> None:
        """
        Load MobileNetV3-SSD model.
        
        Args:
            weights_path: Not used for torchvision pretrained models.
        """
        # Load pretrained model
        weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        self.model = ssdlite320_mobilenet_v3_large(weights=weights)
        self.model.to(self.device)
        self.model.eval()
        
        # Handle quantization
        if self.variant == "int8":
            self._quantize_model()
        
        self.is_loaded = True
    
    def _quantize_model(self) -> None:
        """Apply dynamic quantization to the model."""
        try:
            # Dynamic quantization supports nn.Linear and nn.LSTM/RNN
            # Conv2d requires static quantization
            self.model = torch.quantization.quantize_dynamic(
                self.model,
                {torch.nn.Linear},
                dtype=torch.qint8
            )
            print("Applied dynamic INT8 quantization to Linear layers")
        except Exception as e:
            print(f"Quantization failed: {e}")
    
    def preprocess(self, image: np.ndarray) -> Tuple[torch.Tensor, float, Tuple[float, float]]:
        """
        Preprocess image for MobileNet-SSD using letterboxing.
        
        Args:
            image: Input image (H, W, C) in BGR format.
        
        Returns:
            tensor: Preprocessed tensor (1, C, H, W).
            ratio: Scale ratio.
            padding: (dw, dh) padding.
        """
        # Convert BGR to RGB
        if image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Letterbox resize
        target_size = 320  # SSDLite320 expects 320x320
        padded_img, ratio, padding = letterbox_image(image, (target_size, target_size), color=(128, 128, 128))
        
        # Convert to float and normalize to [0, 1]
        padded_img = padded_img.astype(np.float32) / 255.0
        
        # Convert to tensor (C, H, W)
        tensor = torch.from_numpy(padded_img).permute(2, 0, 1).float()
        
        # Add batch dimension
        tensor = tensor.unsqueeze(0)
        
        return tensor.to(self.device), ratio, padding
    
    def predict(self, image: np.ndarray) -> List[Detection]:
        """
        Run MobileNet-SSD inference.
        
        Args:
            image: Input image (H, W, C) in BGR format.
        
        Returns:
            List of Detection objects.
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")
        
        # Preprocess
        tensor, ratio, (dw, dh) = self.preprocess(image)
        
        # Inference
        with torch.no_grad():
            outputs = self.model(tensor)
        
        # Parse outputs
        detections = []
        
        if len(outputs) > 0:
            output = outputs[0]
            boxes = output['boxes'].cpu().numpy()
            scores = output['scores'].cpu().numpy()
            labels = output['labels'].cpu().numpy()
            
            # Padding offsets (dw/2, dh/2) were applied during preprocess
            pad_w, pad_h = dw // 2, dh // 2
            
            for i in range(len(boxes)):
                if scores[i] >= self.confidence_threshold:
                    x1, y1, x2, y2 = boxes[i]
                    
                    # Remove padding
                    x1 -= pad_w
                    y1 -= pad_h
                    x2 -= pad_w
                    y2 -= pad_h
                    
                    # Scale back to original
                    x1 /= ratio
                    y1 /= ratio
                    x2 /= ratio
                    y2 /= ratio
                    
                    class_id_91 = int(labels[i])
                    
                    # Map to 80 classes if possible
                    if class_id_91 in self.coco91_to_80:
                        class_id = self.coco91_to_80[class_id_91]
                        class_name = self.class_names[class_id]
                        
                        detections.append(Detection(
                            class_id=class_id,
                            class_name=class_name,
                            confidence=float(scores[i]),
                            bbox=(float(x1), float(y1), float(x2), float(y2))
                        ))
        
        return detections
    
    def predict_batch(self, images: List[np.ndarray]) -> List[List[Detection]]:
        """Batch inference."""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")
        
        # Preprocess batch
        preprocessed = [self.preprocess(img) for img in images]
        tensors = [p[0].squeeze(0) for p in preprocessed]
        ratios = [p[1] for p in preprocessed]
        paddings = [p[2] for p in preprocessed]
        
        batch = torch.stack(tensors)
        
        # Inference
        with torch.no_grad():
            outputs = self.model(batch)
        
        # Parse outputs for each image
        all_detections = []
        for idx, output in enumerate(outputs):
            detections = []
            ratio = ratios[idx]
            dw, dh = paddings[idx]
            pad_w, pad_h = dw // 2, dh // 2
            
            boxes = output['boxes'].cpu().numpy()
            scores = output['scores'].cpu().numpy()
            labels = output['labels'].cpu().numpy()
            
            for i in range(len(boxes)):
                if scores[i] >= self.confidence_threshold:
                    x1, y1, x2, y2 = boxes[i]
                    
                    # Unpad
                    x1 -= pad_w
                    y1 -= pad_h
                    x2 -= pad_w
                    y2 -= pad_h
                    
                    # Unscale
                    x1 /= ratio
                    y1 /= ratio
                    x2 /= ratio
                    y2 /= ratio
                    
                    class_id_91 = int(labels[i])
                    
                    # Map to 80 classes
                    if class_id_91 in self.coco91_to_80:
                        class_id = self.coco91_to_80[class_id_91]
                        class_name = self.class_names[class_id]
                        
                        detections.append(Detection(
                            class_id=class_id,
                            class_name=class_name,
                            confidence=float(scores[i]),
                            bbox=(float(x1), float(y1), float(x2), float(y2))
                        ))
            
            all_detections.append(detections)
        
        return all_detections
