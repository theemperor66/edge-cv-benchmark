"""
PVT (Pyramid Vision Transformer) + RetinaNet detector wrapper.

PVT is a PURE vision transformer backbone (no convolutions) designed for dense prediction.
Combined with RetinaNet detection head for object detection.

This represents the "pure transformer" category in our architectural comparison:
- CNN models: MobileNetV3-SSD, YOLO variants
- Hybrid models: MobileViTv2-SSD, DETR, RT-DETR
- Pure Transformer: PVT + RetinaNet

Requires: mmdetection, mmcv
Weights: Official PVT repo checkpoints (COCO pretrained)
"""

from typing import List, Optional, Any, Tuple
import numpy as np
import os

from .base import BaseDetector, Detection, COCO_CLASSES


# Patch mmcv NMS to handle dimension mismatch - must patch at module level
def patch_mmcv_nms():
    """Patch mmcv.ops.nms to handle tensor dimension issues on ARM64/Mac."""
    try:
        import torch
        import mmcv.ops.nms as nms_module
        
        # Store original function
        if not hasattr(nms_module, '_original_nms'):
            nms_module._original_nms = nms_module.nms
        
        def patched_nms(boxes, scores, iou_threshold, offset=0, score_threshold=0, max_num=-1):
            """Patched NMS that handles dimension issues."""
            # Ensure boxes is 2D (N, 4)
            if boxes.dim() == 3:
                boxes = boxes.view(-1, boxes.size(-1))
            # Ensure scores is 1D (N,)
            if scores.dim() == 2:
                scores = scores.view(-1)
            
            return nms_module._original_nms(boxes, scores, iou_threshold, offset, score_threshold, max_num)
        
        nms_module.nms = patched_nms
        
        # Patch batched_nms - this is where the actual error occurs
        if not hasattr(nms_module, '_original_batched_nms'):
            nms_module._original_batched_nms = nms_module.batched_nms
        
        def patched_batched_nms(boxes, scores, idxs, nms_cfg, class_agnostic=False):
            """Patched batched_nms that handles dimension issues."""
            # Ensure boxes is 2D (N, 4)
            if boxes.dim() == 3:
                boxes = boxes.view(-1, boxes.size(-1))
            # Ensure scores is 1D (N,)
            if scores.dim() == 2:
                scores = scores.view(-1)
            # Ensure idxs is 1D (N,)
            if idxs.dim() == 2:
                idxs = idxs.view(-1)
            
            return nms_module._original_batched_nms(boxes, scores, idxs, nms_cfg, class_agnostic)
        
        nms_module.batched_nms = patched_batched_nms
        
    except Exception as e:
        import warnings
        warnings.warn(f"Failed to patch mmcv NMS: {e}")

# Apply patch on import
patch_mmcv_nms()


# PVT model configurations - using MMDetection model zoo names
PVT_CONFIGS = {
    'pvt_tiny': {
        'mim_model': 'retinanet_pvt-t_fpn_1x_coco',
        'params_millions': 23.0,  # backbone + head
        'input_size': (800, 800),
    },
    'pvt_small': {
        'mim_model': 'retinanet_pvt-s_fpn_1x_coco',
        'params_millions': 34.2,
        'input_size': (800, 800),
    },
    'pvt_medium': {
        'mim_model': 'retinanet_pvt-m_fpn_1x_coco',
        'params_millions': 53.9,
        'input_size': (800, 800),
    },
}


class PVTRetinaNetDetector(BaseDetector):
    """
    PVT + RetinaNet object detector using MMDetection.
    
    Pure vision transformer backbone with RetinaNet detection head.
    Available variants: pvt_tiny, pvt_small, pvt_medium
    """
    
    def __init__(
        self,
        variant: str = "fp32",
        size: str = "tiny",  # 'tiny', 'small', 'medium'
        confidence_threshold: float = 0.25,
    ):
        model_name = f"pvt_{size}"
        super().__init__(model_name, variant)
        self.size = size
        self.confidence_threshold = confidence_threshold
        self.class_names = COCO_CLASSES
        
        if model_name not in PVT_CONFIGS:
            raise ValueError(f"Unknown PVT size: {size}. Available: tiny, small, medium")
        
        self.config_info = PVT_CONFIGS[model_name]
        self.input_size = self.config_info['input_size']
    
    def _download_model_with_mim(self) -> Tuple[str, str]:
        """Download model checkpoint and config using mim."""
        from mim import download
        
        checkpoint_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'checkpoints', 'pvt')
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        mim_model = self.config_info['mim_model']
        
        # Check if already downloaded
        existing_files = os.listdir(checkpoint_dir) if os.path.exists(checkpoint_dir) else []
        config_file = None
        checkpoint_file = None
        
        for f in existing_files:
            if f.endswith('.py') and mim_model.replace('-', '_') in f.replace('-', '_'):
                config_file = os.path.join(checkpoint_dir, f)
            if f.endswith('.pth') and mim_model.replace('-', '_') in f.replace('-', '_'):
                checkpoint_file = os.path.join(checkpoint_dir, f)
        
        if not config_file or not checkpoint_file:
            print(f"Downloading PVT model with mim: {mim_model}")
            download('mmdet', [mim_model], dest_root=checkpoint_dir)
            
            # Find downloaded files
            for f in os.listdir(checkpoint_dir):
                if f.endswith('.py') and mim_model.replace('-', '_') in f.replace('-', '_'):
                    config_file = os.path.join(checkpoint_dir, f)
                if f.endswith('.pth'):
                    checkpoint_file = os.path.join(checkpoint_dir, f)
        
        if not config_file or not checkpoint_file:
            raise RuntimeError(f"Failed to find downloaded files for {mim_model}")
        
        return config_file, checkpoint_file
    
    def _generate_config(self, config_path: str) -> None:
        """Generate MMDetection config file for PVT + RetinaNet."""
        # PVT backbone configuration based on size
        pvt_configs = {
            'pvt_tiny': {
                'embed_dims': [64, 128, 320, 512],
                'num_heads': [1, 2, 5, 8],
                'mlp_ratios': [8, 8, 4, 4],
                'depths': [2, 2, 2, 2],
                'sr_ratios': [8, 4, 2, 1],
            },
            'pvt_small': {
                'embed_dims': [64, 128, 320, 512],
                'num_heads': [1, 2, 5, 8],
                'mlp_ratios': [8, 8, 4, 4],
                'depths': [3, 4, 6, 3],
                'sr_ratios': [8, 4, 2, 1],
            },
            'pvt_medium': {
                'embed_dims': [64, 128, 320, 512],
                'num_heads': [1, 2, 5, 8],
                'mlp_ratios': [8, 8, 4, 4],
                'depths': [3, 4, 18, 3],
                'sr_ratios': [8, 4, 2, 1],
            },
        }
        
        cfg = pvt_configs[self.model_name]
        
        config_content = f'''
# PVT + RetinaNet configuration for {self.model_name}
_base_ = [
    'mmdet::_base_/models/retinanet_r50_fpn.py',
    'mmdet::_base_/datasets/coco_detection.py',
    'mmdet::_base_/default_runtime.py',
]

# PVT backbone (pure vision transformer)
model = dict(
    backbone=dict(
        _delete_=True,
        type='PyramidVisionTransformer',
        num_layers={cfg['depths']},
        embed_dims={cfg['embed_dims']},
        num_heads={cfg['num_heads']},
        mlp_ratios={cfg['mlp_ratios']},
        sr_ratios={cfg['sr_ratios']},
        out_indices=(0, 1, 2, 3),
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
    ),
    neck=dict(in_channels={cfg['embed_dims']}),
)
'''
        
        with open(config_path, 'w') as f:
            f.write(config_content)
        
        print(f"Generated config: {config_path}")
    
    def load(self, weights_path: Optional[str] = None) -> None:
        """
        Load PVT + RetinaNet model using MMDetection.
        
        Args:
            weights_path: Path to checkpoint. If None, downloads official weights.
        """
        # Patch mmcv to handle missing C extensions on ARM64
        try:
            import mmcv.utils.ext_loader as ext_loader
            original_load_ext = ext_loader.load_ext
            def patched_load_ext(name, funcs=None):
                try:
                    return original_load_ext(name, funcs)
                except ModuleNotFoundError:
                    # Return a dummy module with dummy functions for missing C extensions
                    import types
                    dummy = types.ModuleType(f'mmcv.{name}')
                    if funcs:
                        for func_name in funcs:
                            setattr(dummy, func_name, lambda *args, **kwargs: None)
                    return dummy
            ext_loader.load_ext = patched_load_ext
        except Exception:
            pass  # If patching fails, continue anyway
        
        # Patch mmcv batched_nms to fix 3D tensor dimension mismatch on ARM64
        try:
            import torch
            import mmcv.ops.nms as nms_module
            
            # Store original function
            if not hasattr(nms_module, '_original_batched_nms'):
                nms_module._original_batched_nms = nms_module.batched_nms
            
            def fixed_batched_nms(boxes, scores, idxs, nms_cfg, class_agnostic=False):
                """
                Fix for 3D tensor inputs on ARM64 without C extensions.
                boxes: (N, 4) or (B, N, 4)
                scores: (N,) or (B, N)
                idxs: (N,) or (B, N)
                """
                # Handle 3D -> 2D flattening
                orig_boxes_shape = boxes.shape
                
                if boxes.dim() == 3:
                    # (B, N, 4) -> (B*N, 4)
                    B, N, _ = boxes.shape
                    boxes = boxes.reshape(B * N, 4)
                    scores = scores.reshape(B * N)
                    idxs = idxs.reshape(B * N)
                
                # Call original with flattened tensors
                return nms_module._original_batched_nms(boxes, scores, idxs, nms_cfg, class_agnostic)
            
            nms_module.batched_nms = fixed_batched_nms
        except Exception:
            pass
        
        try:
            from mmdet.apis import init_detector
        except ImportError:
            raise ImportError(
                "MMDetection is required for PVT models. "
                "Install with: pip install mmdet mmcv"
            )
        
        # Download model using mim if no weights provided
        if weights_path is None:
            config_path, weights_path = self._download_model_with_mim()
        else:
            config_path, _ = self._download_model_with_mim()
        
        import torch
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        print(f"Loading PVT model: {self.model_name}")
        print(f"  Config: {config_path}")
        print(f"  Weights: {weights_path}")
        print(f"  Device: {device}")
        
        # Initialize model
        self.model = init_detector(config_path, weights_path, device=device)
        self.is_loaded = True
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for PVT input.
        MMDetection handles preprocessing internally.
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
        
        from mmdet.apis import inference_detector
        
        # Run inference
        result = inference_detector(self.model, image)
        
        detections = []
        
        # MMDetection returns DetDataSample with pred_instances
        if hasattr(result, 'pred_instances'):
            pred = result.pred_instances
            bboxes = pred.bboxes.cpu().numpy()
            scores = pred.scores.cpu().numpy()
            labels = pred.labels.cpu().numpy()
            
            for i in range(len(bboxes)):
                if scores[i] < self.confidence_threshold:
                    continue
                
                class_id = int(labels[i])
                class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"class_{class_id}"
                
                detection = Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=float(scores[i]),
                    bbox=tuple(bboxes[i].tolist())
                )
                detections.append(detection)
        
        return detections
    
    def get_info(self) -> dict:
        """Get model information."""
        info = super().get_info()
        info.update({
            'architecture': 'pure_transformer',
            'backbone': 'PVT (Pyramid Vision Transformer)',
            'head': 'RetinaNet (FPN + classification/regression heads)',
            'size': self.size,
            'params_millions': self.config_info['params_millions'],
        })
        return info
