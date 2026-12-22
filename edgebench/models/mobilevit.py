"""
MobileViT detector wrapper (classification-backed placeholder).

This wraps a timm MobileViT backbone to measure latency/energy on edge
hardware. Since timm does not ship an object detection head for MobileViT,
this implementation returns an empty detection list. It still exercises the
model forward pass so you can benchmark throughput/energy; accuracy will be
near zero until a detection head is added.
"""

from typing import List, Optional
import numpy as np
import cv2

try:
    import torch
    import timm
except Exception:  # pragma: no cover - handled at runtime
    torch = None
    timm = None

from .base import BaseDetector, Detection


class MobileViTDetector(BaseDetector):
    """
    Lightweight MobileViT wrapper for benchmarking.
    """

    def __init__(
        self,
        model_name: str = "mobilevit_s",
        variant: str = "fp32",
        confidence_threshold: float = 0.25,
    ):
        super().__init__(model_name, variant)
        self.confidence_threshold = confidence_threshold
        # MobileViT is typically evaluated at 256x256
        self.input_size = (256, 256)
        self.device = None

    def load(self, weights_path: Optional[str] = None) -> None:
        """
        Load MobileViT backbone via timm.

        Note: Detection head is not implemented; this is primarily for
        throughput/energy benchmarking.
        """
        if timm is None or torch is None:
            raise ImportError("timm and torch are required for MobileViT. Install timm>=0.9.")

        supported_variants = ["fp32", "int8"]
        if self.variant.lower() not in supported_variants:
            raise ValueError(f"Variant {self.variant} not supported for MobileViT. Supported: {supported_variants}")

        self.device = torch.device("cpu")
        model_name = self.model_name
        if weights_path:
            model_name = weights_path

        self.model = timm.create_model(model_name, pretrained=True)
        self.model.to(self.device)
        self.model.eval()

        if self.variant.lower() == "int8":
            try:
                # Apply dynamic quantization to Linear layers
                # Note: Conv2d quantization is tricky dynamically in eager mode,
                # but Linear dynamic quantization is robust.
                self.model = torch.quantization.quantize_dynamic(
                    self.model,
                    {torch.nn.Linear},
                    dtype=torch.qint8
                )
                print(f"Applied dynamic INT8 quantization to {model_name} (Linear layers)")
            except Exception as e:
                print(f"Failed to apply quantization: {e}")
                # Fallback to fp32 if quantization fails, but warn
                pass

        self.is_loaded = True

    def preprocess(self, image: np.ndarray):
        """
        Basic preprocessing: BGR->RGB, resize to input_size, normalize, to tensor.
        """
        if image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        target_w, target_h = self.input_size
        image = cv2.resize(image, (target_w, target_h))
        image = image.astype(np.float32) / 255.0

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image = (image - mean) / std

        tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(self.device)
        return tensor

    def predict(self, image: np.ndarray) -> List[Detection]:
        """
        Run forward pass. Returns empty detections (no detection head attached).
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")

        _ = self.model(self.preprocess(image))
        # Placeholder: no detection head available, so we return no detections.
        return []

    def predict_batch(self, images: List[np.ndarray]) -> List[List[Detection]]:
        """Batch inference for benchmarking; detections remain empty."""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")

        batch = torch.cat([self.preprocess(img) for img in images], dim=0)
        _ = self.model(batch)
        return [[] for _ in images]
