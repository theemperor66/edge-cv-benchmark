"""
ViTDet (Vision Transformer for Detection) wrapper.

ViTDet is a PURE vision transformer architecture for object detection.
Paper: "Exploring Plain Vision Transformer Backbones for Object Detection"
Authors: Yanghao Li, Hanzi Mao, Ross Girshick, Kaiming He (Meta AI)

This represents the "pure transformer" category - entire backbone is ViT.
Available via Detectron2 with COCO pretrained weights.

Variants: ViTDet-B (Base), ViTDet-L (Large), ViTDet-H (Huge)
"""

from typing import List, Optional, Any, Dict
import numpy as np
import os

from .base import BaseDetector, Detection, COCO_CLASSES


# ViTDet model configurations
VITDET_CONFIGS = {
    'vitdet_b': {
        'backbone': 'ViT-Base',
        'layers': 12,
        'hidden_dim': 768,
        'heads': 12,
        'params_millions': 89.0,  # with Mask R-CNN head
        'default_input_size': (800, 1333),  # short side 800, max 1333
    },
    'vitdet_l': {
        'backbone': 'ViT-Large', 
        'layers': 24,
        'hidden_dim': 1024,
        'heads': 16,
        'params_millions': 308.0,
        'default_input_size': (800, 1333),
    },
    'vitdet_h': {
        'backbone': 'ViT-Huge',
        'layers': 32,
        'hidden_dim': 1280,
        'heads': 16,
        'params_millions': 632.0,
        'default_input_size': (800, 1333),
    },
}


class ViTDetDetector(BaseDetector):
    """
    ViTDet object detector using Detectron2.
    
    Pure vision transformer backbone with Mask R-CNN detection head.
    Available variants: vitdet_b (Base), vitdet_l (Large), vitdet_h (Huge)
    """
    
    def __init__(
        self,
        variant: str = "fp32",
        size: str = "b",  # 'b' for base, 'l' for large, 'h' for huge
        confidence_threshold: float = 0.25,
    ):
        model_name = f"vitdet_{size}"
        super().__init__(model_name, variant)
        self.size = size
        self.confidence_threshold = confidence_threshold
        self.class_names = COCO_CLASSES
        self.predictor = None
        
        if model_name not in VITDET_CONFIGS:
            raise ValueError(f"Unknown ViTDet size: {size}. Available: b, l, h")
        
        self.config_info = VITDET_CONFIGS[model_name]
        self.input_size = self.config_info['default_input_size']
    
    def load(self, weights_path: Optional[str] = None) -> None:
        """
        Load ViTDet model using Detectron2.
        
        Args:
            weights_path: Path to checkpoint. If None, uses default COCO weights.
        """
        try:
            from detectron2.config import get_cfg
            from detectron2.engine import DefaultPredictor
            from detectron2 import model_zoo
        except ImportError:
            raise ImportError(
                "Detectron2 is required for ViTDet models. "
                "Install with: pip install detectron2"
            )
        
        import torch
        
        # ViTDet uses LazyConfig (Python-based configs)
        from detectron2.config import LazyConfig, instantiate
        from detectron2.checkpoint import DetectionCheckpointer
        
        # Map size to config file (Python-based LazyConfig)
        config_map = {
            'b': 'common/models/mask_rcnn_vitdet.py',
            'l': 'common/models/mask_rcnn_vitdet.py',  # Same config, different weights
            'h': 'common/models/mask_rcnn_vitdet.py',
        }
        
        # ViTDet model URLs from Detectron2 model zoo
        weight_urls = {
            'b': 'https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/mask_rcnn_vitdet_b/f325346929/model_final_61ccd1.pkl',
            'l': 'https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/mask_rcnn_vitdet_l/f325599698/model_final_6146ed.pkl',
            'h': 'https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/mask_rcnn_vitdet_h/f329145471/model_final_7224f1.pkl',
        }
        
        try:
            config_file = config_map.get(self.size, config_map['b'])
            config_path = model_zoo.get_config_file(config_file)
            cfg = LazyConfig.load(config_path)
            
            # Determine device
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            
            print(f"Loading ViTDet model: {self.model_name}")
            print(f"  Device: {device}")
            
            # Instantiate model from config
            self.model = instantiate(cfg.model)
            self.model.to(device)
            self.model.eval()
            self.device = device
            
            # Load weights
            weights_url = weight_urls.get(self.size, weight_urls['b'])
            checkpointer = DetectionCheckpointer(self.model)
            checkpointer.load(weights_url)
            
            self.cfg = cfg
            self.is_loaded = True
            return  # Early return on success
            
        except Exception as e:
            print(f"ViTDet LazyConfig failed: {e}")
            raise RuntimeError(
                f"ViTDet config not found. Error: {e}"
            )
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for ViTDet input.
        Detectron2 handles preprocessing internally.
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
        
        import torch
        from detectron2.data import transforms as T
        from detectron2.structures import Instances
        
        # Prepare input in Detectron2 format
        height, width = image.shape[:2]
        
        # Apply transforms (resize to model input size)
        aug = T.ResizeShortestEdge(
            short_edge_length=self.input_size[0],
            max_size=self.input_size[1]
        )
        image_transformed = aug.get_transform(image).apply_image(image)
        
        # Convert to tensor
        # Fixed 22 Dec 2026: the detectron2 config of ViTDet expects RGB, the prototype passed BGR.
        image_tensor = torch.as_tensor(image_transformed[:, :, ::-1].astype("float32").transpose(2, 0, 1).copy())
        
        # Create input dict
        inputs = [{
            "image": image_tensor,
            "height": height,
            "width": width,
        }]
        
        # Run inference
        with torch.no_grad():
            outputs = self.model(inputs)[0]
        
        detections = []
        
        # Parse Detectron2 outputs
        instances = outputs.get("instances", None)
        if instances is not None and len(instances) > 0:
            instances = instances.to("cpu")
            boxes = instances.pred_boxes.tensor.numpy()
            scores = instances.scores.numpy()
            classes = instances.pred_classes.numpy()
            
            for i in range(len(boxes)):
                class_id = int(classes[i])
                class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"class_{class_id}"
                
                detection = Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=float(scores[i]),
                    bbox=tuple(boxes[i].tolist())
                )
                detections.append(detection)
        
        return detections
    
    def get_info(self) -> dict:
        """Get model information."""
        info = super().get_info()
        info.update({
            'architecture': 'pure_transformer',
            'backbone': f'ViT-{self.size.upper()} (Vision Transformer)',
            'head': 'Mask R-CNN / Faster R-CNN',
            'size': self.size,
            'params_millions': self.config_info['params_millions'],
        })
        return info
