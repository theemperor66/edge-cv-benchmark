"""
MobileViTv2 + SSD detector using Apple's pre-trained weights.
"""

from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from .base import BaseDetector, Detection, COCO_CLASSES


class MobileViTv2SSDDetector(BaseDetector):
    """
    MobileViTv2 + SSD detector using Apple's pre-trained COCO weights.
    Available sizes: 0.5 (2M), 0.75 (3.6M), 1.0 (5.6M), 1.5 (11.3M), 2.0 (19.1M)
    """
    
    def __init__(
        self,
        model_name: str = "mobilevitv2_ssd",
        variant: str = "fp32",
        width_multiplier: float = 1.0,  # 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0
        confidence_threshold: float = 0.01,  # Standard threshold
        nms_threshold: float = 0.5
    ):
        super().__init__(model_name, variant)
        self.width_multiplier = width_multiplier
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.device = torch.device("cpu")
        self.num_classes = 81  # 80 COCO + background
        self.class_names = COCO_CLASSES
        self.input_size = (320, 320)
        self.opts = None
        
    def load(self, weights_path: Optional[str] = None) -> None:
        """Load MobileViTv2-SSD model using CVNets' original SSD implementation."""
        if weights_path is None:
            weights_path = f"weights/mobilevitv2_ssd/coco-ssd-mobilevitv2-{self.width_multiplier}.pt"
        
        yaml_path = f"weights/mobilevitv2_ssd/coco-ssd-mobilevitv2-{self.width_multiplier}.yaml"

        import argparse

        from cvnets import get_model, modeling_arguments
        from options.utils import load_config_file

        parser = argparse.ArgumentParser()
        modeling_arguments(parser)
        opts = parser.parse_args([])
        setattr(opts, "common.config_file", yaml_path)
        opts = load_config_file(opts)

        # Ensure COCO background class is included (0 = background, 1..80 = COCO)
        setattr(opts, "model.detection.n_classes", self.num_classes)

        # Keep NMS/threshold settings consistent with requested params
        setattr(opts, "model.detection.ssd.nms_iou_threshold", self.nms_threshold)
        setattr(opts, "model.detection.ssd.conf_threshold", self.confidence_threshold)

        # Ensure backbone width multiplier matches the checkpoint
        setattr(opts, "model.classification.mitv2.width_multiplier", self.width_multiplier)

        # Read input size from YAML (image_augmentation.resize.size is [H, W])
        resize_size = getattr(opts, "image_augmentation.resize.size", [320, 320])
        if isinstance(resize_size, (list, tuple)) and len(resize_size) == 2:
            self.input_size = (int(resize_size[1]), int(resize_size[0]))

        # Build model
        model = get_model(opts, category="detection", model_name="ssd")

        # Load weights (CVNets zoo checkpoints here are state_dict OrderedDict)
        state_dict = torch.load(weights_path, map_location=self.device)
        model.load_state_dict(state_dict, strict=True)

        model.to(self.device)
        model.eval()

        self.opts = opts
        self.model = model
        self.is_loaded = True
        print(f"Loaded MobileViTv2-SSD from {weights_path}")
    
    def _get_resize_hw(self) -> Tuple[int, int]:
        if self.opts is None:
            return self.input_size[1], self.input_size[0]

        resize_size = getattr(self.opts, "image_augmentation.resize.size", [320, 320])
        if isinstance(resize_size, (list, tuple)) and len(resize_size) == 2:
            return int(resize_size[0]), int(resize_size[1])

        return self.input_size[1], self.input_size[0]
    
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_rgb)

        resize_h, resize_w = self._get_resize_hw()
        image_resized = image_pil.resize((resize_w, resize_h), Image.BICUBIC)

        tensor = torch.from_numpy(np.array(image_resized)).permute(2, 0, 1).float() / 255.0

        if self.opts is not None:
            mean_std_enable = getattr(
                self.opts,
                "image_augmentation.to_tensor.mean_std_normalization.enable",
                False,
            )
            if mean_std_enable:
                mean = getattr(
                    self.opts,
                    "image_augmentation.to_tensor.mean_std_normalization.mean",
                    None,
                )
                std = getattr(
                    self.opts,
                    "image_augmentation.to_tensor.mean_std_normalization.std",
                    None,
                )
                if mean is not None and std is not None:
                    mean_t = torch.tensor(mean).view(3, 1, 1)
                    std_t = torch.tensor(std).view(3, 1, 1)
                    tensor = (tensor - mean_t) / std_t

        return tensor.unsqueeze(0).to(self.device)
    
    def predict(self, image: np.ndarray) -> List[Detection]:
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")

        orig_h, orig_w = image.shape[:2]
        tensor = self.preprocess(image)

        with torch.no_grad():
            det = self.model.predict(tensor)

        boxes = det.boxes.detach().cpu().numpy() if det.boxes is not None else np.zeros((0, 4))
        scores = det.scores.detach().cpu().numpy() if det.scores is not None else np.zeros((0,))
        labels = det.labels.detach().cpu().numpy() if det.labels is not None else np.zeros((0,), dtype=np.int64)

        detections: List[Detection] = []
        for box, score, label in zip(boxes, scores, labels):
            if float(score) < self.confidence_threshold:
                continue

            class_idx = int(label)
            if class_idx <= 0:
                continue

            coco_class_id = class_idx - 1
            if coco_class_id < 0 or coco_class_id >= len(self.class_names):
                continue

            # CVNets returns boxes in percent coordinates
            x1 = float(box[0] * orig_w)
            y1 = float(box[1] * orig_h)
            x2 = float(box[2] * orig_w)
            y2 = float(box[3] * orig_h)

            detections.append(
                Detection(
                    class_id=coco_class_id,
                    class_name=self.class_names[coco_class_id],
                    confidence=float(score),
                    bbox=(x1, y1, x2, y2),
                )
            )

        return detections

    def _parse_outputs(self, outputs, orig_w: int, orig_h: int) -> List[Detection]:
        return []
    
    def predict_batch(self, images: List[np.ndarray]) -> List[List[Detection]]:
        """Batch inference."""
        return [self.predict(img) for img in images]
