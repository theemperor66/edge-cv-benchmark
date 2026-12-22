"""
Base detector interface and detection data structures.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple, Optional, Any
import numpy as np
import cv2


@dataclass
class Detection:
    """Single object detection result."""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2 (normalized or pixel)
    
    # Optional embedding for semantic search
    embedding: Optional[np.ndarray] = None
    
    def to_dict(self) -> dict:
        """Convert to dictionary for storage."""
        return {
            'class_id': self.class_id,
            'class_name': self.class_name,
            'confidence': self.confidence,
            'bbox_x1': self.bbox[0],
            'bbox_y1': self.bbox[1],
            'bbox_x2': self.bbox[2],
            'bbox_y2': self.bbox[3],
        }
    
    def bbox_area(self) -> float:
        """Compute bounding box area."""
        return (self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1])


def letterbox_image(image: np.ndarray, expected_size: Tuple[int, int], color: Tuple[int, int, int] = (114, 114, 114)) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """
    Resize image with unchanged aspect ratio using padding (letterboxing).
    
    Args:
        image: Input image (H, W, C).
        expected_size: Target size (W, H).
        color: Padding color.
    
    Returns:
        padded_image: Resized and padded image.
        ratio: Scale ratio (new / old).
        (dw, dh): Padding width and height (total).
    """
    ih, iw = image.shape[:2]
    ew, eh = expected_size
    
    # Scale ratio (new / old)
    r = min(eh / ih, ew / iw)
    
    # Compute padding
    new_unpad = (int(round(iw * r)), int(round(ih * r)))
    dw, dh = ew - new_unpad[0], eh - new_unpad[1]  # Wh padding
    
    # Resize
    if (iw, ih) != new_unpad:
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
        
    # Add padding
    # Divide padding by 2 to center the image
    top, bottom = dh // 2, dh - (dh // 2)
    left, right = dw // 2, dw - (dw // 2)
    
    padded_image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    
    return padded_image, r, (dw, dh)


class BaseDetector(ABC):
    """
    Abstract base class for all object detectors.
    Provides a unified interface for inference regardless of the underlying framework.
    """
    
    def __init__(self, model_name: str, variant: str = "fp32"):
        self.model_name = model_name
        self.variant = variant
        self.model = None
        self.input_size: Tuple[int, int] = (640, 480)  # width, height
        self.class_names: List[str] = []
        self.is_loaded = False
    
    @abstractmethod
    def load(self, weights_path: Optional[str] = None) -> None:
        """
        Load model weights.
        
        Args:
            weights_path: Path to weights file, or None to use default/pretrained.
        """
        pass
    
    @abstractmethod
    def predict(self, image: np.ndarray) -> List[Detection]:
        """
        Run inference on a single image.
        
        Args:
            image: Input image as numpy array (H, W, C) in BGR or RGB format.
        
        Returns:
            List of Detection objects.
        """
        pass
    
    def predict_batch(self, images: List[np.ndarray]) -> List[List[Detection]]:
        """
        Run inference on a batch of images.
        Default implementation processes sequentially; subclasses can override for true batching.
        
        Args:
            images: List of input images.
        
        Returns:
            List of detection lists, one per image.
        """
        return [self.predict(img) for img in images]
    
    @abstractmethod
    def preprocess(self, image: np.ndarray) -> Any:
        """
        Preprocess image for model input.
        
        Args:
            image: Raw input image.
        
        Returns:
            Preprocessed tensor/array ready for inference.
        """
        pass
    
    def set_input_size(self, width: int, height: int) -> None:
        """Set the input resolution for inference."""
        self.input_size = (width, height)
    
    def warmup(self, num_iterations: int = 10) -> None:
        """
        Warm up the model with dummy inferences.
        Helps stabilize timing measurements.
        """
        dummy_image = np.zeros((self.input_size[1], self.input_size[0], 3), dtype=np.uint8)
        for _ in range(num_iterations):
            self.predict(dummy_image)
    
    def get_info(self) -> dict:
        """Get model information."""
        return {
            'model_name': self.model_name,
            'variant': self.variant,
            'input_size': self.input_size,
            'num_classes': len(self.class_names),
            'is_loaded': self.is_loaded,
        }
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model_name}, variant={self.variant})"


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
