"""
Dataset loading utilities for evaluation.
Supports COCO format and simple image directories.
"""

import os
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Generator
import cv2
import numpy as np


@dataclass
class GroundTruthBox:
    """Ground truth bounding box annotation."""
    image_id: str
    class_id: int
    class_name: str
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    area: float
    is_crowd: bool = False


@dataclass
class ImageSample:
    """Single image sample with metadata."""
    image_id: str
    file_path: str
    width: int
    height: int
    annotations: List[GroundTruthBox]


class COCODataset:
    """
    COCO-format dataset loader.
    
    Expected structure:
        dataset_root/
            annotations/
                instances_val2017.json
            val2017/
                000000000139.jpg
                ...
    """
    
    def __init__(
        self,
        root_path: str,
        annotation_file: str = "annotations/instances_val2017.json",
        images_dir: str = "val2017"
    ):
        """
        Initialize COCO dataset.
        
        Args:
            root_path: Root directory of the dataset.
            annotation_file: Relative path to annotation JSON file.
            images_dir: Relative path to images directory.
        """
        self.root_path = Path(root_path)
        self.annotation_path = self.root_path / annotation_file
        self.images_dir = self.root_path / images_dir
        
        self.samples: List[ImageSample] = []
        self.class_names: Dict[int, str] = {}
        self.class_id_map: Dict[int, int] = {}  # COCO ID to sequential ID
        
        self._loaded = False
    
    def load(self, max_images: Optional[int] = None) -> None:
        """
        Load annotations from COCO JSON file.
        
        Args:
            max_images: Maximum number of images to load (for subset).
        """
        if not self.annotation_path.exists():
            raise FileNotFoundError(f"Annotation file not found: {self.annotation_path}")
        
        with open(self.annotation_path, 'r') as f:
            coco_data = json.load(f)
        
        # Build category mapping
        for cat in coco_data.get('categories', []):
            coco_id = cat['id']
            name = cat['name']
            # Map COCO category IDs to sequential IDs (0-79 for 80 classes)
            seq_id = len(self.class_id_map)
            self.class_id_map[coco_id] = seq_id
            self.class_names[seq_id] = name
        
        # Build image info mapping
        image_info = {}
        for img in coco_data.get('images', []):
            image_info[img['id']] = {
                'file_name': img['file_name'],
                'width': img['width'],
                'height': img['height'],
            }
        
        # Group annotations by image
        annotations_by_image: Dict[int, List[dict]] = {}
        for ann in coco_data.get('annotations', []):
            img_id = ann['image_id']
            if img_id not in annotations_by_image:
                annotations_by_image[img_id] = []
            annotations_by_image[img_id].append(ann)
        
        # Build samples
        image_ids = list(image_info.keys())
        if max_images:
            image_ids = image_ids[:max_images]
        
        for img_id in image_ids:
            info = image_info[img_id]
            file_path = str(self.images_dir / info['file_name'])
            
            # Convert annotations
            gt_boxes = []
            for ann in annotations_by_image.get(img_id, []):
                # COCO bbox format: [x, y, width, height]
                x, y, w, h = ann['bbox']
                # Convert to x1, y1, x2, y2
                x1, y1, x2, y2 = x, y, x + w, y + h
                
                coco_cat_id = ann['category_id']
                seq_id = self.class_id_map.get(coco_cat_id, 0)
                
                gt_boxes.append(GroundTruthBox(
                    image_id=str(img_id),
                    class_id=seq_id,
                    class_name=self.class_names.get(seq_id, 'unknown'),
                    bbox=(x1, y1, x2, y2),
                    area=ann.get('area', w * h),
                    is_crowd=ann.get('iscrowd', 0) == 1,
                ))
            
            self.samples.append(ImageSample(
                image_id=str(img_id),
                file_path=file_path,
                width=info['width'],
                height=info['height'],
                annotations=gt_boxes,
            ))
        
        self._loaded = True
        print(f"Loaded {len(self.samples)} images with {len(self.class_names)} classes")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> ImageSample:
        return self.samples[idx]
    
    def get_image(self, idx: int) -> np.ndarray:
        """Load image as numpy array (BGR)."""
        sample = self.samples[idx]
        image = cv2.imread(sample.file_path)
        if image is None:
            raise IOError(f"Failed to load image: {sample.file_path}")
        return image
    
    def iter_images(
        self,
        resize_to: Optional[Tuple[int, int]] = None
    ) -> Generator[Tuple[ImageSample, np.ndarray], None, None]:
        """
        Iterate over images with optional resizing.
        
        Args:
            resize_to: Target size (width, height) or None for original.
        
        Yields:
            (ImageSample, numpy image) tuples.
        """
        for sample in self.samples:
            image = cv2.imread(sample.file_path)
            if image is None:
                print(f"Warning: Failed to load {sample.file_path}")
                continue
            
            if resize_to:
                image = cv2.resize(image, resize_to)
            
            yield sample, image
    
    def get_class_name(self, class_id: int) -> str:
        """Get class name by ID."""
        return self.class_names.get(class_id, f'class_{class_id}')


class ImageLoader:
    """
    Simple image loader for directories without annotations.
    Useful for latency benchmarks where ground truth isn't needed.
    """
    
    def __init__(
        self,
        image_dir: str,
        extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp')
    ):
        """
        Initialize image loader.
        
        Args:
            image_dir: Directory containing images.
            extensions: Tuple of valid file extensions.
        """
        self.image_dir = Path(image_dir)
        self.extensions = extensions
        self.image_paths: List[Path] = []
        
        self._scan_directory()
    
    def _scan_directory(self) -> None:
        """Scan directory for image files."""
        if not self.image_dir.exists():
            raise FileNotFoundError(f"Directory not found: {self.image_dir}")
        
        for ext in self.extensions:
            self.image_paths.extend(self.image_dir.glob(f'*{ext}'))
            self.image_paths.extend(self.image_dir.glob(f'*{ext.upper()}'))
        
        self.image_paths.sort()
        print(f"Found {len(self.image_paths)} images in {self.image_dir}")
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> np.ndarray:
        """Load image by index."""
        return cv2.imread(str(self.image_paths[idx]))
    
    def get_path(self, idx: int) -> str:
        """Get image path by index."""
        return str(self.image_paths[idx])
    
    def iter_images(
        self,
        resize_to: Optional[Tuple[int, int]] = None,
        max_images: Optional[int] = None
    ) -> Generator[Tuple[str, np.ndarray], None, None]:
        """
        Iterate over images.
        
        Args:
            resize_to: Target size (width, height) or None.
            max_images: Maximum number of images to yield.
        
        Yields:
            (image_path, numpy image) tuples.
        """
        paths = self.image_paths[:max_images] if max_images else self.image_paths
        
        for path in paths:
            image = cv2.imread(str(path))
            if image is None:
                continue
            
            if resize_to:
                image = cv2.resize(image, resize_to)
            
            yield str(path), image
    
    def get_random_image(self, resize_to: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """Get a random image."""
        import random
        idx = random.randint(0, len(self.image_paths) - 1)
        image = cv2.imread(str(self.image_paths[idx]))
        if resize_to:
            image = cv2.resize(image, resize_to)
        return image


def create_test_images(
    output_dir: str,
    num_images: int = 100,
    size: Tuple[int, int] = (640, 480)
) -> None:
    """
    Create synthetic test images for benchmarking.
    
    Args:
        output_dir: Directory to save images.
        num_images: Number of images to create.
        size: Image size (width, height).
    """
    import random
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for i in range(num_images):
        # Create random colored image with some shapes
        image = np.random.randint(0, 255, (size[1], size[0], 3), dtype=np.uint8)
        
        # Add some random rectangles (simulating objects)
        for _ in range(random.randint(1, 5)):
            x1 = random.randint(0, size[0] - 100)
            y1 = random.randint(0, size[1] - 100)
            x2 = x1 + random.randint(50, 150)
            y2 = y1 + random.randint(50, 150)
            color = tuple(random.randint(0, 255) for _ in range(3))
            cv2.rectangle(image, (x1, y1), (x2, y2), color, -1)
        
        cv2.imwrite(str(output_path / f"test_{i:04d}.jpg"), image)
    
    print(f"Created {num_images} test images in {output_dir}")
