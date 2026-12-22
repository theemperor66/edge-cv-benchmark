import json
import os
import cv2
from pathlib import Path
from tqdm import tqdm
import datetime

def yolo_to_coco(dataset_dir, output_file, class_names=None):
    """
    Convert YOLO dataset structure to COCO JSON format.
    dataset_dir: Path to dataset root containing 'images' and 'labels' directories
    output_file: Path to save the JSON file
    class_names: List of class names (defaults to COCO 80 classes)
    """
    dataset_path = Path(dataset_dir)
    images_dir = dataset_path / 'images'
    labels_dir = dataset_path / 'labels'
    
    # Standard COCO 80 classes if not provided
    if class_names is None:
        class_names = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 
            'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 
            'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 
            'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 
            'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 
            'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 
            'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 
            'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 
            'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 
            'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
        ]

    coco_dict = {
        "info": {
            "year": datetime.datetime.now().year,
            "version": "1.0",
            "description": "Converted from YOLO format",
            "contributor": "",
            "url": "",
            "date_created": datetime.datetime.now().isoformat()
        },
        "licenses": [],
        "categories": [],
        "images": [],
        "annotations": []
    }

    # Add categories
    for i, name in enumerate(class_names):
        coco_dict["categories"].append({
            "id": i,  # 0-indexed for internal consistency with our evaluator
            "name": name,
            "supercategory": "none"
        })

    # Find images (recursive search)
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    image_files = []
    
    # Try direct images/ folder first, otherwise look for train/val subfolders
    if (images_dir / 'train2017').exists(): # COCO standard
        search_dirs = [images_dir / 'train2017']
    elif (images_dir / 'train').exists(): # YOLO standard
        search_dirs = [images_dir / 'train', images_dir / 'val']
    else:
        search_dirs = [images_dir]

    for d in search_dirs:
        if d.exists():
            for ext in image_extensions:
                image_files.extend(d.rglob(f'*{ext}'))

    annotation_id = 0
    
    print(f"Found {len(image_files)} images...")
    
    for img_id, img_path in enumerate(tqdm(image_files)):
        # Read image to get dimensions
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Warning: Could not read {img_path}")
            continue
        h, w = img.shape[:2]
        
        # Add image info
        # Store relative path from dataset root to be generic
        try:
            rel_path = img_path.relative_to(images_dir)
        except ValueError:
            rel_path = img_path.name
            
        coco_dict["images"].append({
            "id": img_id,
            "width": w,
            "height": h,
            "file_name": str(rel_path) 
        })
        
        # Find corresponding label file
        # Check standard locations: labels/name.txt or labels/split/name.txt
        label_name = img_path.stem + '.txt'
        label_file = None
        
        # Try parallel structure first (images/train/x.jpg -> labels/train/x.txt)
        # Get path relative to images/
        try:
            rel_img_dir = img_path.parent.relative_to(images_dir)
            potential_label = labels_dir / rel_img_dir / label_name
            if potential_label.exists():
                label_file = potential_label
        except ValueError:
            pass

        # Fallback to simple search
        if label_file is None:
             if (labels_dir / label_name).exists():
                 label_file = labels_dir / label_name
        
        if label_file and label_file.exists():
            with open(label_file, 'r') as f:
                lines = f.readlines()
                
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    
                    # Convert YOLO (normalized center xywh) to COCO (pixel top-left xywh)
                    x_c, y_c = x_center * w, y_center * h
                    box_w, box_h = width * w, height * h
                    x1 = x_c - box_w / 2
                    y1 = y_c - box_h / 2
                    
                    coco_dict["annotations"].append({
                        "id": annotation_id,
                        "image_id": img_id,
                        "category_id": cls_id,
                        "bbox": [x1, y1, box_w, box_h],
                        "area": box_w * box_h,
                        "iscrowd": 0
                    })
                    annotation_id += 1
        else:
            # print(f"No label found for {img_path.name}")
            pass

    # Save JSON
    with open(output_file, 'w') as f:
        json.dump(coco_dict, f, indent=2)
    print(f"Converted {len(coco_dict['images'])} images and {len(coco_dict['annotations'])} annotations to {output_file}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="Path to YOLO dataset root")
    parser.add_argument("--output", required=True, help="Output JSON file path")
    args = parser.parse_args()
    
    yolo_to_coco(args.dataset, args.output)
