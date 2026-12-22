"""
Model factory for creating detector instances.
"""

from typing import Optional, Dict, List, Tuple
from .base import BaseDetector
from .yolo import YOLODetector, YOLOv5Detector, YOLOv8Detector
from .mobilenet_ssd import MobileNetSSDDetector
from .mobilevit import MobileViTDetector
from .mobilevit_ssd import MobileViTSSDLiteDetector
from .detr import DETRDetector
from .mobilevitv2_ssd import MobileViTv2SSDDetector
from .yolo_nas import YOLONASDetector
from .rtdetr import RTDETRDetector
from .pvt_retinanet import PVTRetinaNetDetector
from .vitdet import ViTDetDetector
from .litert import LiteRTDetector


# Registry of available models
MODEL_REGISTRY: Dict[str, type] = {
    'yolov5n': YOLOv5Detector,
    'yolov5s': YOLOv5Detector,
    'yolov8n': YOLOv8Detector,
    'yolov8s': YOLOv8Detector,
    'yolo12n': YOLODetector,
    'yolo12s': YOLODetector,
    'yolov12n': YOLODetector,
    'yolov12s': YOLODetector,
    'yolo26n': YOLODetector,
    'yolo26s': YOLODetector,
    'yolov8s_ptq': YOLOv8Detector,   # static PTQ INT8 (train2017 calib) — same arch as yolov8s; int8 variant only
    'yolov8s_qat': YOLOv8Detector,   # QAT-seeded INT8 (core-torch fake-quant, Route B) — same arch as yolov8s
    'mobilenetv3_ssd': MobileNetSSDDetector,
    'mobilevit_s': MobileViTDetector, # Original wrapper (backbone only)
    'mobilevit_s_ssd': MobileViTSSDLiteDetector, # New SSDLite wrapper
    'detr': DETRDetector,
    'mobilevitv2_ssd_0.5': MobileViTv2SSDDetector,
    'mobilevitv2_ssd_1.0': MobileViTv2SSDDetector,
    'yolo_nas_s': YOLONASDetector,
    # Hybrid: CNN backbone + Transformer encoder-decoder
    'rtdetr_l': RTDETRDetector,
    'rtdetr_x': RTDETRDetector,
    # Pure Transformer: PVT backbone + RetinaNet head
    'pvt_tiny': PVTRetinaNetDetector,
    'pvt_small': PVTRetinaNetDetector,
    'pvt_medium': PVTRetinaNetDetector,
    # Pure Transformer: ViTDet (Vision Transformer for Detection)
    'vitdet_b': ViTDetDetector,
    'vitdet_l': ViTDetDetector,
}

# Model configurations
MODEL_CONFIGS = {
    'yolov5n': {
        'family': 'yolo',
        'framework': 'ultralytics',
        'default_input_size': (640, 640),
        'params_millions': 1.9,
        'flops_gflops': 4.5,
    },
    'yolov5s': {
        'family': 'yolo',
        'framework': 'ultralytics',
        'default_input_size': (640, 640),
        'params_millions': 7.2,
        'flops_gflops': 16.5,
    },
    'yolov8n': {
        'family': 'yolo',
        'framework': 'ultralytics',
        'default_input_size': (640, 640),
        'params_millions': 3.2,
        'flops_gflops': 8.7,
    },
    'yolo12n': {
        'family': 'yolo',
        'framework': 'ultralytics',
        'default_input_size': (640, 640),
        'params_millions': 2.60,
        'flops_gflops': 6.7,
        'architecture': 'hybrid',
    },
    'yolo12s': {
        'family': 'yolo',
        'framework': 'ultralytics',
        'default_input_size': (640, 640),
        'params_millions': 9.29,
        'flops_gflops': 21.7,
        'architecture': 'hybrid',
    },
    'yolov8s': {
        'family': 'yolo',
        'framework': 'ultralytics',
        'default_input_size': (640, 640),
        'params_millions': 11.2,
        'flops_gflops': 28.6,
    },
    'yolo26n': {
        'family': 'yolo',
        'framework': 'ultralytics',
        'default_input_size': (640, 640),
        'params_millions': 2.57,
        'flops_gflops': 6.1,
        'architecture': 'cnn',  # NMS-free/end2end, no transformer backbone
    },
    'yolo26s': {
        'family': 'yolo',
        'framework': 'ultralytics',
        'default_input_size': (640, 640),
        'params_millions': 10.01,
        'flops_gflops': 22.8,
        'architecture': 'cnn',  # NMS-free/end2end, no transformer backbone
    },
    'yolov8s_ptq': {            # static post-training INT8 of yolov8s (300-img train2017 calib); arch identical to yolov8s
        'family': 'yolo',
        'framework': 'ultralytics',
        'default_input_size': (640, 640),
        'params_millions': 11.2,
        'flops_gflops': 28.6,
        'architecture': 'cnn',
    },
    'yolov8s_qat': {            # QAT-seeded INT8 of yolov8s (core-torch fake-quant, Route B); arch identical to yolov8s
        'family': 'yolo',
        'framework': 'ultralytics',
        'default_input_size': (640, 640),
        'params_millions': 11.2,
        'flops_gflops': 28.6,
        'architecture': 'cnn',
    },
    'mobilenetv3_ssd': {
        'family': 'mobilenet',
        'framework': 'torchvision',
        'default_input_size': (320, 320),
        'params_millions': 3.4,
        'flops_gflops': 0.58,
    },
    'mobilevit_s': {
        'family': 'mobilevit',
        'framework': 'timm',
        'default_input_size': (256, 256),
        'params_millions': 5.6,  # approximate
        'flops_gflops': 1.0,     # approximate
    },
    'mobilevit_s_ssd': {
        'family': 'mobilevit',
        'framework': 'timm+torchvision',
        'default_input_size': (320, 320),
        'params_millions': 6.0,  # backbone + head
        'flops_gflops': 1.5,
    },
    'detr': {
        'family': 'transformer',
        'framework': 'transformers',
        'default_input_size': (512, 512),  # Reduced for edge (default 800x1333)
        'params_millions': 41.0,
        'flops_gflops': 86.0,
        'architecture': 'hybrid',
    },
    'mobilevitv2_ssd_0.5': {
        'family': 'mobilevit',
        'framework': 'cvnets',
        'default_input_size': (320, 320),
        'params_millions': 2.0,
        'flops_gflops': 0.9,
    },
    'mobilevitv2_ssd_1.0': {
        'family': 'mobilevit',
        'framework': 'cvnets',
        'default_input_size': (320, 320),
        'params_millions': 5.6,
        'flops_gflops': 1.8,
    },
    'yolo_nas_s': {
        'family': 'yolo',
        'framework': 'ultralytics',
        'default_input_size': (640, 640),
        'params_millions': 12.2,
        'flops_gflops': 16.0,
    },
    # RT-DETR: Hybrid (CNN backbone + Transformer)
    'rtdetr_l': {
        'family': 'transformer',
        'framework': 'ultralytics',
        'default_input_size': (640, 640),
        'params_millions': 32.0,
        'flops_gflops': 110.0,
        'architecture': 'hybrid',
    },
    'rtdetr_x': {
        'family': 'transformer',
        'framework': 'ultralytics',
        'default_input_size': (640, 640),
        'params_millions': 67.0,
        'flops_gflops': 234.0,
        'architecture': 'hybrid',
    },
    # PVT: Pure Vision Transformer backbone
    'pvt_tiny': {
        'family': 'transformer',
        'framework': 'mmdetection',
        'default_input_size': (512, 512),  # Reduced for edge (default 800x1333)
        'params_millions': 23.0,
        'flops_gflops': 45.0,
        'architecture': 'pure_transformer',
    },
    'pvt_small': {
        'family': 'transformer',
        'framework': 'mmdetection',
        'default_input_size': (512, 512),  # Reduced for edge
        'params_millions': 34.2,
        'flops_gflops': 75.0,
        'architecture': 'pure_transformer',
    },
    'pvt_medium': {
        'family': 'transformer',
        'framework': 'mmdetection',
        'default_input_size': (512, 512),  # Reduced for edge
        'params_millions': 53.9,
        'flops_gflops': 130.0,
        'architecture': 'pure_transformer',
    },
    # ViTDet: Pure Vision Transformer backbone
    'vitdet_b': {
        'family': 'transformer',
        'framework': 'detectron2',
        'default_input_size': (512, 512),  # Reduced for edge (default 800x1333)
        'params_millions': 89.0,
        'flops_gflops': 200.0,
        'architecture': 'pure_transformer',
    },
    'vitdet_l': {
        'family': 'transformer',
        'framework': 'detectron2',
        'default_input_size': (512, 512),  # Reduced for edge
        'params_millions': 308.0,
        'flops_gflops': 600.0,
        'architecture': 'pure_transformer',
    },
}


def create_detector(
    model_name: str,
    variant: str = "fp32",
    input_size: Optional[Tuple[int, int]] = None,
    confidence_threshold: float = 0.25,
    auto_load: bool = True
) -> BaseDetector:
    """
    Factory function to create detector instances.
    
    Args:
        model_name: Name of the model (e.g., 'yolov8n', 'mobilenetv3_ssd').
        variant: Model variant ('fp32', 'int8').
        input_size: Input resolution (width, height). If None, uses model default.
        confidence_threshold: Detection confidence threshold.
        auto_load: Whether to automatically load model weights.
    
    Returns:
        Configured BaseDetector instance.
    
    Raises:
        ValueError: If model_name is not in registry.
    """
    if model_name not in MODEL_REGISTRY:
        available = ', '.join(MODEL_REGISTRY.keys())
        raise ValueError(f"Unknown model: {model_name}. Available: {available}")
    
    detector_class = MODEL_REGISTRY[model_name]
    
    # Check for LiteRT/TFLite variant first
    if variant in ["int8", "tflite"] and (model_name.startswith("yolo") or "yolo" in model_name):
        detector = LiteRTDetector(
            model_name=model_name,
            variant=variant,
            confidence_threshold=confidence_threshold,
        )
        if input_size:
            detector.set_input_size(input_size[0], input_size[1])
        elif model_name in MODEL_CONFIGS:
            default_size = MODEL_CONFIGS[model_name]['default_input_size']
            detector.set_input_size(default_size[0], default_size[1])
        
        if auto_load:
            detector.load()
        return detector
    
    # Create detector based on type
    if model_name.startswith('yolov5'):
        size = model_name[-1]  # 'n' or 's'
        detector = YOLOv5Detector(variant=variant, size=size)
    elif model_name.startswith('yolov8'):
        size = model_name[-1]
        detector = YOLOv8Detector(variant=variant, size=size)
    elif model_name == 'mobilenetv3_ssd':
        detector = MobileNetSSDDetector(variant=variant, confidence_threshold=confidence_threshold)
    elif model_name == 'mobilevit_s_ssd':
        # Pass the backbone name expected by timm ('mobilevit_s')
        detector = MobileViTSSDLiteDetector(model_name='mobilevit_s', variant=variant, confidence_threshold=confidence_threshold)
    elif model_name == 'detr':
        detector = DETRDetector(variant=variant, confidence_threshold=confidence_threshold)
    elif model_name.startswith('mobilevitv2_ssd'):
        # MobileViTv2-SSD: use CVNets' own SSD post-processing. For mAP, keep a low score threshold.
        width = float(model_name.split('_')[-1])  # Extract 0.5 or 1.0
        mobilevit_threshold = min(confidence_threshold, 0.01)
        detector = MobileViTv2SSDDetector(
            variant=variant,
            width_multiplier=width,
            confidence_threshold=mobilevit_threshold,
        )
    elif model_name == 'yolo_nas_s':
        detector = YOLONASDetector(variant=variant, size='s', confidence_threshold=confidence_threshold)
    elif model_name.startswith('rtdetr'):
        # RT-DETR: Hybrid (CNN backbone + Transformer)
        size = model_name.split('_')[-1]  # 'l' or 'x'
        detector = RTDETRDetector(variant=variant, size=size, confidence_threshold=confidence_threshold)
    elif model_name.startswith('pvt_'):
        # PVT + RetinaNet: Pure Vision Transformer
        size = model_name.split('_')[-1]  # 'tiny', 'small', 'medium'
        detector = PVTRetinaNetDetector(variant=variant, size=size, confidence_threshold=confidence_threshold)
    elif model_name.startswith('vitdet_'):
        # ViTDet: Pure Vision Transformer backbone
        size = model_name.split('_')[-1]  # 'b', 'l', 'h'
        detector = ViTDetDetector(variant=variant, size=size, confidence_threshold=confidence_threshold)
    else:
        detector = detector_class(model_name=model_name, variant=variant)
    
    # Set input size
    if input_size:
        detector.set_input_size(input_size[0], input_size[1])
    elif model_name in MODEL_CONFIGS:
        default_size = MODEL_CONFIGS[model_name]['default_input_size']
        detector.set_input_size(default_size[0], default_size[1])
    
    # Load weights if requested
    if auto_load:
        detector.load()
    
    return detector


def get_available_models() -> List[str]:
    """Get list of available model names."""
    return list(MODEL_REGISTRY.keys())


def get_model_info(model_name: str) -> dict:
    """Get model configuration and metadata."""
    if model_name not in MODEL_CONFIGS:
        return {}
    return MODEL_CONFIGS[model_name].copy()


def get_all_conditions(
    models: List[str],
    variants: List[str],
    resolutions: List[Tuple[int, int]]
) -> List[dict]:
    """
    Generate all experiment conditions (model × variant × resolution).
    
    Returns:
        List of condition dictionaries.
    """
    conditions = []
    for model in models:
        for variant in variants:
            for resolution in resolutions:
                condition_id = f"{model}_{variant}_{resolution[0]}x{resolution[1]}"
                conditions.append({
                    'condition_id': condition_id,
                    'model_name': model,
                    'variant': variant,
                    'resolution': resolution,
                })
    return conditions
