"""
Accuracy evaluation for object detection models.
Computes mAP, precision, recall using COCO-style evaluation.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import numpy as np
from tqdm import tqdm

from ..models.base import Detection
from .dataset import COCODataset, ImageSample, GroundTruthBox


def compute_iou(box1: Tuple[float, ...], box2: Tuple[float, ...]) -> float:
    """
    Compute Intersection over Union (IoU) between two boxes.
    
    Args:
        box1, box2: Boxes in (x1, y1, x2, y2) format.
    
    Returns:
        IoU value between 0 and 1.
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    # Intersection area
    inter_width = max(0, x2 - x1)
    inter_height = max(0, y2 - y1)
    inter_area = inter_width * inter_height
    
    # Union area
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - inter_area
    
    if union_area <= 0:
        return 0.0
    
    return inter_area / union_area


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """
    Compute Average Precision using 101-point interpolation (COCO style).
    
    Args:
        recalls: Array of recall values (sorted ascending).
        precisions: Array of precision values.
    
    Returns:
        Average Precision value.
    """
    # Append sentinel values
    recalls = np.concatenate([[0.0], recalls, [1.0]])
    precisions = np.concatenate([[1.0], precisions, [0.0]])
    
    # Make precision monotonically decreasing
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])
    
    # 101-point interpolation
    recall_points = np.linspace(0, 1, 101)
    ap = 0.0
    for r in recall_points:
        # Find precision at this recall level
        idx = np.where(recalls >= r)[0]
        if len(idx) > 0:
            ap += precisions[idx[0]]
    
    return ap / 101


@dataclass
class EvaluationResult:
    """Result of accuracy evaluation."""
    map_50: float  # mAP at IoU=0.5
    map_50_95: float  # mAP at IoU=[0.5:0.95]
    precision: float
    recall: float
    
    # Per-class metrics
    per_class_ap: Dict[str, float] = field(default_factory=dict)
    
    # Counts
    num_images: int = 0
    num_predictions: int = 0
    num_ground_truth: int = 0
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            'map_50': self.map_50,
            'map_50_95': self.map_50_95,
            'precision': self.precision,
            'recall': self.recall,
            'num_images': self.num_images,
            'num_predictions': self.num_predictions,
            'num_ground_truth': self.num_ground_truth,
            'true_positives': self.true_positives,
            'false_positives': self.false_positives,
            'false_negatives': self.false_negatives,
        }


class AccuracyEvaluator:
    """
    COCO-style accuracy evaluator for object detection.
    """
    
    def __init__(
        self,
        iou_thresholds: Optional[List[float]] = None,
        score_threshold: float = 0.001
    ):
        """
        Initialize evaluator.
        
        Args:
            iou_thresholds: List of IoU thresholds for mAP computation.
                           Default: [0.5, 0.55, ..., 0.95] for mAP@[0.5:0.95]
            score_threshold: Minimum confidence score to consider a prediction.
        """
        if iou_thresholds is None:
            iou_thresholds = [0.5 + 0.05 * i for i in range(10)]  # 0.5 to 0.95
        
        self.iou_thresholds = iou_thresholds
        self.score_threshold = score_threshold
        
        # Accumulated predictions and ground truths by class
        self.predictions_by_class: Dict[int, List[dict]] = {}
        self.ground_truths_by_class: Dict[int, List[dict]] = {}
        self.num_images = 0
    
    def reset(self) -> None:
        """Reset accumulated data."""
        self.predictions_by_class = {}
        self.ground_truths_by_class = {}
        self.num_images = 0
    
    def add_predictions(
        self,
        image_id: str,
        predictions: List[Detection],
        ground_truths: List[GroundTruthBox]
    ) -> None:
        """
        Add predictions and ground truths for a single image.
        
        Args:
            image_id: Unique image identifier.
            predictions: List of Detection objects from model.
            ground_truths: List of GroundTruthBox annotations.
        """
        self.num_images += 1
        
        # Add predictions
        for pred in predictions:
            if pred.confidence < self.score_threshold:
                continue
            
            cls_id = pred.class_id
            if cls_id not in self.predictions_by_class:
                self.predictions_by_class[cls_id] = []
            
            self.predictions_by_class[cls_id].append({
                'image_id': image_id,
                'bbox': pred.bbox,
                'score': pred.confidence,
            })
        
        # Add ground truths
        for gt in ground_truths:
            if gt.is_crowd:
                continue  # Skip crowd annotations
            
            cls_id = gt.class_id
            if cls_id not in self.ground_truths_by_class:
                self.ground_truths_by_class[cls_id] = []
            
            self.ground_truths_by_class[cls_id].append({
                'image_id': image_id,
                'bbox': gt.bbox,
                'used': False,  # Track if matched
            })
    
    def compute_metrics(self) -> EvaluationResult:
        """
        Compute mAP and other metrics from accumulated predictions.
        
        Returns:
            EvaluationResult with all computed metrics.
        """
        # Get all class IDs
        all_classes = set(self.predictions_by_class.keys()) | set(self.ground_truths_by_class.keys())
        
        # Compute AP for each class at each IoU threshold
        class_aps: Dict[int, Dict[float, float]] = {}
        
        total_tp = 0
        total_fp = 0
        total_fn = 0
        
        for cls_id in all_classes:
            class_aps[cls_id] = {}
            
            preds = self.predictions_by_class.get(cls_id, [])
            gts = self.ground_truths_by_class.get(cls_id, [])
            
            if not gts:
                # No ground truths: all predictions are FP
                total_fp += len(preds)
                for iou_thresh in self.iou_thresholds:
                    class_aps[cls_id][iou_thresh] = 0.0
                continue
            
            if not preds:
                # No predictions: all ground truths are FN
                total_fn += len(gts)
                for iou_thresh in self.iou_thresholds:
                    class_aps[cls_id][iou_thresh] = 0.0
                continue
            
            # Sort predictions by score (descending)
            preds = sorted(preds, key=lambda x: x['score'], reverse=True)
            
            # Compute AP at each IoU threshold
            for iou_thresh in self.iou_thresholds:
                # Reset GT used flags
                for gt in gts:
                    gt['used'] = False
                
                tp = np.zeros(len(preds))
                fp = np.zeros(len(preds))
                
                for pred_idx, pred in enumerate(preds):
                    best_iou = 0.0
                    best_gt_idx = -1
                    
                    # Find best matching ground truth for this prediction
                    for gt_idx, gt in enumerate(gts):
                        if gt['used']:
                            continue
                        if gt['image_id'] != pred['image_id']:
                            continue
                        
                        iou = compute_iou(pred['bbox'], gt['bbox'])
                        if iou > best_iou:
                            best_iou = iou
                            best_gt_idx = gt_idx
                    
                    if best_iou >= iou_thresh and best_gt_idx >= 0:
                        tp[pred_idx] = 1
                        gts[best_gt_idx]['used'] = True
                    else:
                        fp[pred_idx] = 1
                
                # Compute cumulative sums
                tp_cum = np.cumsum(tp)
                fp_cum = np.cumsum(fp)
                
                # Compute precision and recall
                num_gt = len(gts)
                recalls = tp_cum / num_gt
                precisions = tp_cum / (tp_cum + fp_cum)
                
                # Compute AP
                ap = compute_ap(recalls, precisions)
                class_aps[cls_id][iou_thresh] = ap
                
                # Count TP/FP/FN at IoU=0.5 for overall precision/recall
                if iou_thresh == 0.5:
                    total_tp += int(tp.sum())
                    total_fp += int(fp.sum())
                    total_fn += num_gt - int(tp.sum())
        
        # Compute mAP across classes
        map_by_iou = {}
        for iou_thresh in self.iou_thresholds:
            aps = [class_aps[cls_id][iou_thresh] for cls_id in all_classes if cls_id in class_aps]
            map_by_iou[iou_thresh] = np.mean(aps) if aps else 0.0
        
        # mAP@0.5
        map_50 = map_by_iou.get(0.5, 0.0)
        
        # mAP@[0.5:0.95]
        map_50_95 = np.mean(list(map_by_iou.values()))
        
        # Overall precision and recall
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        
        # Per-class AP at IoU=0.5
        per_class_ap = {}
        for cls_id in all_classes:
            if cls_id in class_aps:
                per_class_ap[str(cls_id)] = class_aps[cls_id].get(0.5, 0.0)
        
        # Count totals
        total_preds = sum(len(p) for p in self.predictions_by_class.values())
        total_gts = sum(len(g) for g in self.ground_truths_by_class.values())
        
        return EvaluationResult(
            map_50=float(map_50),
            map_50_95=float(map_50_95),
            precision=float(precision),
            recall=float(recall),
            per_class_ap=per_class_ap,
            num_images=self.num_images,
            num_predictions=total_preds,
            num_ground_truth=total_gts,
            true_positives=total_tp,
            false_positives=total_fp,
            false_negatives=total_fn,
        )


def evaluate_model_on_dataset(
    detector,  # BaseDetector
    dataset: COCODataset,
    resize_to: Optional[Tuple[int, int]] = None,
    show_progress: bool = True
) -> EvaluationResult:
    """
    Evaluate a detector on a dataset.
    
    Args:
        detector: Loaded detector model.
        dataset: COCODataset with annotations.
        resize_to: Target resolution (width, height).
        show_progress: Whether to show progress bar.
    
    Returns:
        EvaluationResult with all metrics.
    """
    evaluator = AccuracyEvaluator()
    
    iterator = dataset.iter_images(resize_to=resize_to)
    if show_progress:
        iterator = tqdm(iterator, total=len(dataset), desc="Evaluating")
    
    for sample, image in iterator:
        # Run detection
        predictions = detector.predict(image)
        
        # Add to evaluator
        evaluator.add_predictions(
            image_id=sample.image_id,
            predictions=predictions,
            ground_truths=sample.annotations
        )
    
    return evaluator.compute_metrics()


def compute_map(
    predictions: List[List[Detection]],
    ground_truths: List[List[GroundTruthBox]],
    iou_threshold: float = 0.5
) -> float:
    """
    Simple mAP computation for a list of images.
    
    Args:
        predictions: List of detection lists (one per image).
        ground_truths: List of ground truth lists (one per image).
        iou_threshold: IoU threshold for matching.
    
    Returns:
        mAP value.
    """
    evaluator = AccuracyEvaluator(iou_thresholds=[iou_threshold])
    
    for idx, (preds, gts) in enumerate(zip(predictions, ground_truths)):
        evaluator.add_predictions(
            image_id=str(idx),
            predictions=preds,
            ground_truths=gts
        )
    
    result = evaluator.compute_metrics()
    return result.map_50
