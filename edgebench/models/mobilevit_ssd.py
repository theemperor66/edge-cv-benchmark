"""
MobileViT + SSDLite detector implementation.
Combines a MobileViT backbone (via timm) with an SSDLite detection head.
"""

from typing import List, Optional, Tuple, Dict
import numpy as np
import cv2
import torch
import torch.nn as nn

try:
    import timm
except ImportError:
    timm = None

# Fix import for SSD
try:
    from torchvision.models.detection import SSD
except ImportError:
    from torchvision.models.detection.ssd import SSD

from torchvision.models.detection.anchor_utils import DefaultBoxGenerator
from torchvision.models.detection.ssd import SSDHead
from torchvision.ops.misc import Conv2dNormActivation

from .base import BaseDetector, Detection, COCO_CLASSES


class SSDLiteHead(nn.Module):
    """
    SSDLite Head - using depthwise separable convolutions.
    """
    def __init__(self, in_channels: List[int], num_anchors: List[int], num_classes: int):
        super().__init__()
        self.classification_head = SSDLiteClassificationHead(in_channels, num_anchors, num_classes)
        self.regression_head = SSDLiteRegressionHead(in_channels, num_anchors)

    def forward(self, x: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {
            "bbox_regression": self.regression_head(x),
            "cls_logits": self.classification_head(x),
        }


class SSDLiteClassificationHead(nn.Module):
    def __init__(self, in_channels: List[int], num_anchors: List[int], num_classes: int):
        super().__init__()
        self.num_classes = num_classes
        self.convs = nn.ModuleList()
        for channels, anchors in zip(in_channels, num_anchors):
            self.convs.append(
                nn.Sequential(
                    # Depthwise
                    nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
                    nn.BatchNorm2d(channels),
                    nn.ReLU6(inplace=True),
                    # Pointwise
                    nn.Conv2d(channels, anchors * num_classes, kernel_size=1)
                )
            )

    def forward(self, x: List[torch.Tensor]) -> torch.Tensor:
        results = []
        for feature, conv in zip(x, self.convs):
            results.append(conv(feature))
        
        # Reshape and concat
        # (N, C, H, W) -> (N, H, W, C) -> (N, -1, C)
        all_results = []
        for result in results:
            N, _, H, W = result.shape
            result = result.permute(0, 2, 3, 1).reshape(N, -1, self.num_classes)
            all_results.append(result)
            
        return torch.cat(all_results, dim=1)


class SSDLiteRegressionHead(nn.Module):
    def __init__(self, in_channels: List[int], num_anchors: List[int]):
        super().__init__()
        self.convs = nn.ModuleList()
        for channels, anchors in zip(in_channels, num_anchors):
            self.convs.append(
                nn.Sequential(
                    # Depthwise
                    nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
                    nn.BatchNorm2d(channels),
                    nn.ReLU6(inplace=True),
                    # Pointwise
                    nn.Conv2d(channels, anchors * 4, kernel_size=1)
                )
            )

    def forward(self, x: List[torch.Tensor]) -> torch.Tensor:
        results = []
        for feature, conv in zip(x, self.convs):
            results.append(conv(feature))
            
        all_results = []
        for result in results:
            N, _, H, W = result.shape
            result = result.permute(0, 2, 3, 1).reshape(N, -1, 4)
            all_results.append(result)
            
        return torch.cat(all_results, dim=1)


class MobileViTBackboneWrapper(nn.Module):
    """
    Wraps timm MobileViT to expose features for SSD.
    """
    def __init__(self, model_name: str, pretrained: bool = True):
        super().__init__()
        # features_only=True returns a list of feature maps
        # For mobilevit_s: [32, 64, 96, 128, 640]
        self.model = timm.create_model(model_name, features_only=True, pretrained=pretrained)
        
        # We need to expose out_channels for the SSD builder
        self.feature_info = self.model.feature_info
        self.out_channels = self.model.feature_info.channels()
        
        # We'll use the last feature map from backbone (640 ch)
        # And maybe add extra layers? 
        # SSD usually expects multiple feature maps.
        # We will use indices [4] (640) and maybe [3] (128)?
        # For simplicity and standard practice, we use the last stride 32 features
        # and add extra layers in the SSD model definition.
        
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        features = self.model(x)
        return features


class MobileViTSSDLiteDetector(BaseDetector):
    """
    MobileViT + SSDLite Detector.
    """
    
    def __init__(
        self,
        model_name: str = "mobilevit_s",
        variant: str = "fp32",
        confidence_threshold: float = 0.25,
        nms_threshold: float = 0.45,
    ):
        super().__init__(model_name, variant)
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.device = torch.device("cpu")
        self.class_names = ['__background__'] + COCO_CLASSES
        
        # Default MobileViT input size
        self.input_size = (320, 320)  # SSDLite typical size

    def load(self, weights_path: Optional[str] = None) -> None:
        if timm is None:
            raise ImportError("timm is required for MobileViT")

        # 1. Create Backbone
        backbone = MobileViTBackboneWrapper(self.model_name, pretrained=True)
        
        # 2. Define Extra Layers (to get more feature maps at different scales)
        # MobileViT-S last feature is 640 channels, stride 32
        # We need to downsample further.
        # SSD300 typically has 6 feature maps.
        # SSDLite usually adds extra layers.
        
        # We will follow a similar pattern to MobileNetV3 SSDLite
        # Input: 640 channels
        
        class SSDLiteExtraLayers(nn.Module):
            def __init__(self, in_channels):
                super().__init__()
                self.blocks = nn.ModuleList()
                # 640 -> 256
                self.blocks.append(nn.Sequential(
                    nn.Conv2d(in_channels, 256, 1),
                    nn.BatchNorm2d(256),
                    nn.ReLU6(inplace=True),
                    nn.Conv2d(256, 256, 3, stride=2, padding=1, groups=256), # Depthwise stride 2
                    nn.BatchNorm2d(256),
                    nn.ReLU6(inplace=True),
                    nn.Conv2d(256, 512, 1), # Pointwise
                    nn.BatchNorm2d(512),
                    nn.ReLU6(inplace=True)
                ))
                # 512 -> 256 -> 512 ...
                # Simplified extra layers for SSDLite
                # We want feature maps at decreasing scales.
                # Assuming input is 320x320:
                # Backbone out (stride 32): 10x10 (640ch)
                # Extra 1: 5x5 (512ch)
                # Extra 2: 3x3 (256ch)
                # Extra 3: 1x1 (256ch)
                
                channels = [640, 512, 256, 256]
                for i in range(len(channels) - 1):
                    self.blocks.append(nn.Sequential(
                         nn.Conv2d(channels[i], 128, 1),
                         nn.BatchNorm2d(128),
                         nn.ReLU6(inplace=True),
                         nn.Conv2d(128, 128, 3, stride=2, padding=1, groups=128),
                         nn.BatchNorm2d(128),
                         nn.ReLU6(inplace=True),
                         nn.Conv2d(128, channels[i+1], 1),
                         nn.BatchNorm2d(channels[i+1]),
                         nn.ReLU6(inplace=True)
                    ))

            def forward(self, x):
                results = []
                for block in self.blocks:
                    x = block(x)
                    results.append(x)
                return results

        # Actually, let's keep it simple.
        # We use the built-in SSD class which handles 'extra_layers' if we structure it right.
        # But constructing `SSD` requires careful handling of backbone feature return.
        
        # Let's manually construct the SSD logic or use the SSD class properly.
        # SSD class expects:
        # backbone(x) -> features (Dict or List)
        # We'll wrapper backbone to return the last feature map
        
        class BackboneWithExtras(nn.Module):
            def __init__(self, backbone):
                super().__init__()
                self.backbone = backbone
                # Extra layers similar to SSDLite
                # In: 640ch (10x10)
                # Out 1: 5x5 (512)
                self.extra1 = nn.Sequential(
                    nn.Conv2d(640, 256, 1), nn.ReLU6(inplace=True),
                    nn.Conv2d(256, 256, 3, stride=2, padding=1, groups=256), nn.ReLU6(inplace=True),
                    nn.Conv2d(256, 512, 1), nn.ReLU6(inplace=True)
                )
                # Out 2: 3x3 (256)
                self.extra2 = nn.Sequential(
                    nn.Conv2d(512, 128, 1), nn.ReLU6(inplace=True),
                    nn.Conv2d(128, 128, 3, stride=2, padding=1, groups=128), nn.ReLU6(inplace=True),
                    nn.Conv2d(128, 256, 1), nn.ReLU6(inplace=True)
                )
                # Out 3: 2x2 (256)
                self.extra3 = nn.Sequential(
                    nn.Conv2d(256, 128, 1), nn.ReLU6(inplace=True),
                    nn.Conv2d(128, 128, 3, stride=2, padding=1, groups=128), nn.ReLU6(inplace=True),
                    nn.Conv2d(128, 256, 1), nn.ReLU6(inplace=True)
                )
                # Out 4: 1x1 (128)
                self.extra4 = nn.Sequential(
                    nn.Conv2d(256, 64, 1), nn.ReLU6(inplace=True),
                    nn.Conv2d(64, 64, 3, stride=2, padding=1, groups=64), nn.ReLU6(inplace=True),
                    nn.Conv2d(64, 128, 1), nn.ReLU6(inplace=True)
                )
                
                self.out_channels = [640, 512, 256, 256, 128] # 5 feature maps

            def forward(self, x):
                # Get backbone features
                features = self.backbone(x)
                # Features is a list, we want the last one (640 ch)
                x = features[-1]
                
                outputs = [x]
                x = self.extra1(x)
                outputs.append(x)
                x = self.extra2(x)
                outputs.append(x)
                x = self.extra3(x)
                outputs.append(x)
                x = self.extra4(x)
                outputs.append(x)
                
                # Return OrderedDict as expected by SSD
                from collections import OrderedDict
                return OrderedDict([(str(i), v) for i, v in enumerate(outputs)])

        backbone_with_extras = BackboneWithExtras(backbone)
        
        # 3. Anchor Generator
        # We have 5 feature maps
        anchor_generator = DefaultBoxGenerator(
            aspect_ratios=[[2, 3], [2, 3], [2, 3], [2, 3], [2, 3]],
            scales=[0.2, 0.35, 0.5, 0.65, 0.8, 0.95], # Approximate scales
            steps=[32, 64, 128, 160, 320], # Steps depending on resolution (320 input)
        )
        
        # 4. Head
        # SSDLite head
        num_anchors = anchor_generator.num_anchors_per_location()
        head = SSDLiteHead(backbone_with_extras.out_channels, num_anchors, len(self.class_names))
        
        # 5. Assemble SSD
        self.model = SSD(
            backbone=backbone_with_extras,
            anchor_generator=anchor_generator,
            size=(320, 320),
            num_classes=len(self.class_names),
            head=head,
            score_thresh=self.confidence_threshold,
            nms_thresh=self.nms_threshold,
        )
        
        self.model.to(self.device)
        self.model.eval()
        
        if self.variant == "int8":
            self._quantize_model()
            
        self.is_loaded = True
        print(f"Loaded MobileViT-S + SSDLite (Backbone: {self.model_name})")

    def _quantize_model(self):
        try:
             self.model = torch.quantization.quantize_dynamic(
                self.model,
                {torch.nn.Linear},
                dtype=torch.qint8
            )
        except Exception as e:
            print(f"Quantization failed: {e}")

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        if image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
        image = cv2.resize(image, self.input_size)
        image = image.astype(np.float32) / 255.0
        
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image = (image - mean) / std
        
        tensor = torch.from_numpy(image).permute(2, 0, 1).float().unsqueeze(0)
        return tensor.to(self.device)

    def predict(self, image: np.ndarray) -> List[Detection]:
        if not self.is_loaded:
            raise RuntimeError("Model not loaded")
            
        orig_h, orig_w = image.shape[:2]
        tensor = self.preprocess(image)
        
        with torch.no_grad():
            outputs = self.model(tensor)
            
        detections = []
        if len(outputs) > 0:
            output = outputs[0]
            boxes = output['boxes'].cpu().numpy()
            scores = output['scores'].cpu().numpy()
            labels = output['labels'].cpu().numpy()
            
            scale_x = orig_w / self.input_size[0]
            scale_y = orig_h / self.input_size[1]
            
            for i in range(len(boxes)):
                if scores[i] >= self.confidence_threshold:
                    x1, y1, x2, y2 = boxes[i]
                    x1 *= scale_x
                    x2 *= scale_x
                    y1 *= scale_y
                    y2 *= scale_y
                    
                    class_id = int(labels[i])
                    # Fix class name mapping (SSDLite/COCO offset)
                    # The model output class_id is 1-indexed (0 is background)
                    # COCO_CLASSES is 0-indexed.
                    name_idx = class_id 
                    if name_idx < len(self.class_names):
                        class_name = self.class_names[name_idx]
                    else:
                        class_name = str(class_id)

                    detections.append(Detection(
                        class_id=class_id,
                        class_name=class_name,
                        confidence=float(scores[i]),
                        bbox=(float(x1), float(y1), float(x2), float(y2))
                    ))
                    
        return detections
