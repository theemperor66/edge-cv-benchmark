#!/usr/bin/env python3
"""
Benchmark LiteRT (ai-edge-litert) models on COCO val2017 with conf threshold (default 0.25).

- Uses ONLY: ai_edge_litert.interpreter (no tensorflow dependency)
- Handles INT8/UINT8 quantized I/O (and float models)
- Fixes common Mac/Linux error:
    "failed to create XNNPACK runtime ... TfLiteXNNPackDelegate ... failed to prepare"
  by falling back to OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from ai_edge_litert.interpreter import Interpreter, OpResolverType


# COCO class-id mapping (YOLO 0..79 -> COCO 1..90 with gaps)
COCO80_TO_91 = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
    35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
    56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
    67, 70, 72, 73, 74, 75, 76, 77, 78, 79,
    80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
]


class COCODataset:
    def __init__(self, root_path, annotation_file="annotations/instances_val2017.json", images_dir="val2017"):
        self.root_path = Path(root_path)
        self.annotation_file = self.root_path / annotation_file
        self.images_dir = self.root_path / images_dir
        self.coco = None
        self.samples = []

    def load(self):
        self.coco = COCO(str(self.annotation_file))
        image_ids = self.coco.getImgIds()
        for img_id in image_ids:
            img_info = self.coco.loadImgs(img_id)[0]
            self.samples.append(
                {
                    "image_id": img_id,
                    "image_path": str(self.images_dir / img_info["file_name"]),
                    "width": int(img_info["width"]),
                    "height": int(img_info["height"]),
                }
            )
        print(f"Loaded {len(self.samples)} images with {len(self.coco.getCatIds())} classes")

    def __len__(self):
        return len(self.samples)


def letterbox_image(image, new_shape=(640, 640), color=(114, 114, 114)):
    """Resize image with unchanged aspect ratio using padding."""
    shape = image.shape[:2]  # (h, w)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))  # (w, h)

    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return image, r, (left, top)


def scale_coords(x1, y1, x2, y2, meta):
    """Scale xyxy coords from letterboxed input back to original image size."""
    x1 -= meta["pad_x"]
    y1 -= meta["pad_y"]
    x2 -= meta["pad_x"]
    y2 -= meta["pad_y"]

    x1 /= meta["r"]
    y1 /= meta["r"]
    x2 /= meta["r"]
    y2 /= meta["r"]

    x1 = max(0.0, x1)
    y1 = max(0.0, y1)
    x2 = min(float(meta["orig_w"]), x2)
    y2 = min(float(meta["orig_h"]), y2)
    return x1, y1, x2, y2


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _maybe_sigmoid_scores(scores: np.ndarray) -> np.ndarray:
    """
    Some exports output logits instead of probabilities.
    Heuristic: if values are outside [0,1] noticeably, apply sigmoid.
    """
    if scores.size == 0:
        return scores
    mn = float(scores.min())
    mx = float(scores.max())
    if mn < -0.01 or mx > 1.01:
        return _sigmoid(scores)
    return scores


def _decode_boxes_best_effort(raw_boxes: np.ndarray, input_size: tuple[int, int]) -> np.ndarray:
    """
    Try to interpret boxes as one of:
      - cx,cy,w,h
      - x,y,w,h (top-left)
      - x1,y1,x2,y2

    Returns xyxy in input-image coordinates.
    """
    iw, ih = float(input_size[0]), float(input_size[1])
    b = raw_boxes.astype(np.float32)

    # normalization heuristic
    b_norm = b.copy()
    if np.nanmax(np.abs(b_norm)) <= 2.0:
        b_norm[:, [0, 2]] *= iw
        b_norm[:, [1, 3]] *= ih

    def as_cxcywh(bb):
        x, y, w, h = bb[:, 0], bb[:, 1], bb[:, 2], bb[:, 3]
        return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], axis=1)

    def as_tlwh(bb):
        x, y, w, h = bb[:, 0], bb[:, 1], bb[:, 2], bb[:, 3]
        return np.stack([x, y, x + w, y + h], axis=1)

    def as_xyxy(bb):
        return np.stack([bb[:, 0], bb[:, 1], bb[:, 2], bb[:, 3]], axis=1)

    c1 = as_cxcywh(b_norm)
    c2 = as_tlwh(b_norm)
    c3 = as_xyxy(b_norm)

    def validity(xyxy):
        x1, y1, x2, y2 = xyxy[:, 0], xyxy[:, 1], xyxy[:, 2], xyxy[:, 3]
        w = x2 - x1
        h = y2 - y1
        ok = (w > 1.0) & (h > 1.0) & (x1 > -0.2 * iw) & (y1 > -0.2 * ih) & (x2 < 1.2 * iw) & (y2 < 1.2 * ih)
        return float(np.mean(ok)) if ok.size else 0.0

    v1, v2, v3 = validity(c1), validity(c2), validity(c3)
    best = c1
    if v2 > v1 and v2 >= v3:
        best = c2
    elif v3 > v1 and v3 > v2:
        best = c3
    return best


def postprocess_yolo_like(
    raw_boxes: np.ndarray,
    raw_scores: np.ndarray,
    meta: dict,
    conf_threshold=0.25,
    iou_threshold=0.6,
    input_size=(640, 640),
):
    """
    YOLO-like postprocess:
      - raw_boxes: [N,4] (format guessed)
      - raw_scores: [N,C]
    Returns COCO detections (xywh, score, category_id).
    """
    detections = []

    scores = _maybe_sigmoid_scores(raw_scores.astype(np.float32))
    class_ids_all = np.argmax(scores, axis=1).astype(np.int32)
    max_scores_all = np.max(scores, axis=1).astype(np.float32)

    mask = max_scores_all >= float(conf_threshold)
    if not np.any(mask):
        return detections

    boxes = raw_boxes[mask]
    max_scores = max_scores_all[mask]
    class_ids = class_ids_all[mask]

    xyxy = _decode_boxes_best_effort(boxes, input_size)

    # scale back to original and convert to xywh
    boxes_xywh = []
    det_scores = []
    det_cls = []

    for i in range(xyxy.shape[0]):
        x1, y1, x2, y2 = map(float, xyxy[i])
        x1, y1, x2, y2 = scale_coords(x1, y1, x2, y2, meta)
        w = x2 - x1
        h = y2 - y1
        if w <= 0.0 or h <= 0.0:
            continue
        boxes_xywh.append([float(x1), float(y1), float(w), float(h)])
        det_scores.append(float(max_scores[i]))
        det_cls.append(int(class_ids[i]))

    if not boxes_xywh:
        return detections

    boxes_xywh = np.asarray(boxes_xywh, dtype=np.float32)
    det_scores = np.asarray(det_scores, dtype=np.float32)
    det_cls = np.asarray(det_cls, dtype=np.int32)

    # NMS per class
    for cls in np.unique(det_cls):
        cls_mask = det_cls == cls
        cls_boxes = boxes_xywh[cls_mask].tolist()
        cls_scores = det_scores[cls_mask].tolist()

        idxs = cv2.dnn.NMSBoxes(cls_boxes, cls_scores, float(conf_threshold), float(iou_threshold))
        if idxs is None or len(idxs) == 0:
            continue

        idxs = np.array(idxs).reshape(-1).tolist()
        for j in idxs:
            coco_cat = COCO80_TO_91[int(cls)] if 0 <= int(cls) < len(COCO80_TO_91) else int(cls) + 1
            x, y, w, h = cls_boxes[j]
            detections.append(
                {
                    "bbox": [float(x), float(y), float(w), float(h)],
                    "score": float(cls_scores[j]),
                    "category_id": int(coco_cat),
                }
            )

    return detections


class LiteRTDetector:
    def __init__(
        self,
        model_path: str,
        input_size=(640, 640),
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.6,
        num_threads: int = 4,
        disable_default_delegates: bool = False,
    ):
        self.model_path = str(model_path)
        self.input_size = tuple(map(int, input_size))
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.num_threads = int(num_threads)

        # 1) Try normal config (may apply default delegates like XNNPACK)
        # 2) If XNNPACK fails, retry with BUILTIN_WITHOUT_DEFAULT_DELEGATES
        #    (disables default delegates like XNNPACK) :contentReference[oaicite:2]{index=2}
        # 3) If still failing, final fallback to BUILTIN_REF
        tried = []

        def make(op_resolver_type: OpResolverType):
            return Interpreter(
                model_path=self.model_path,
                num_threads=self.num_threads,
                experimental_op_resolver_type=op_resolver_type,
            )

        if disable_default_delegates:
            op_types = [
                OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
                OpResolverType.BUILTIN_REF,
            ]
        else:
            op_types = [
                OpResolverType.AUTO,
                OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
                OpResolverType.BUILTIN_REF,
            ]

        last_err = None
        for op_t in op_types:
            tried.append(op_t.name)
            try:
                self.interpreter = make(op_t)
                self.interpreter.allocate_tensors()
                self.op_resolver_type = op_t
                last_err = None
                break
            except RuntimeError as e:
                last_err = e
                msg = str(e)
                # If it's not XNNPACK-related and we were in AUTO,
                # still allow trying other configs, but this is mainly for that failure mode.
                if "XNNPACK" not in msg and "TfLiteXNNPackDelegate" not in msg:
                    # keep going; BUILTIN_REF can still salvage some models
                    pass

        if last_err is not None:
            raise RuntimeError(
                f"Failed to load model with LiteRT Interpreter. Tried op resolvers: {tried}. "
                f"Last error: {last_err}"
            )

        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        print(f"    Model loaded (LiteRT): {self.model_path}")
        print(f"    OpResolverType: {self.op_resolver_type.name}")
        print(
            f"    Input: shape={self.input_details[0]['shape']}, "
            f"dtype={self.input_details[0]['dtype']}, quant={self.input_details[0]['quantization']}"
        )
        outs = [
            f"shape={o['shape']}, dtype={o['dtype']}, quant={o['quantization']}"
            for o in self.output_details
        ]
        print(f"    Outputs: {outs}")

        self._debug_printed = False

    def preprocess(self, image, float_input_range: str = "0-1"):
        img_lb, r, (pad_x, pad_y) = letterbox_image(image, new_shape=self.input_size)
        img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)

        inp = img_rgb
        in_dtype = self.input_details[0]["dtype"]
        in_scale, in_zero = self.input_details[0]["quantization"]

        # float input
        if in_dtype == np.float32:
            if float_input_range == "0-255":
                inp = inp.astype(np.float32)
            else:
                inp = inp.astype(np.float32) / 255.0
        else:
            # quant input expects integer domain; we start from float32 in [0,1] by default
            f = inp.astype(np.float32) / 255.0
            if in_scale and in_scale > 0:
                q = (f / float(in_scale) + float(in_zero)).round()
                q = np.clip(q, np.iinfo(in_dtype).min, np.iinfo(in_dtype).max).astype(in_dtype)
                inp = q
            else:
                # rare case: integer dtype but quant info missing
                inp = f.astype(in_dtype)

        inp = np.expand_dims(inp, axis=0)

        meta = {
            "r": float(r),
            "pad_x": float(pad_x),
            "pad_y": float(pad_y),
            "orig_w": int(image.shape[1]),
            "orig_h": int(image.shape[0]),
        }
        return inp, meta

    def predict(self, image, float_input_range: str = "0-1", debug_first: bool = False):
        input_data, meta = self.preprocess(image, float_input_range=float_input_range)

        self.interpreter.set_tensor(self.input_details[0]["index"], input_data)
        self.interpreter.invoke()

        outputs = []
        for od in self.output_details:
            out = self.interpreter.get_tensor(od["index"])
            out_scale, out_zero = od["quantization"]
            if out_scale and out_scale > 0:
                out = (out.astype(np.float32) - float(out_zero)) * float(out_scale)
            outputs.append(out)

        # Parse outputs:
        # - common YOLO export: single output [1,84,8400] or [1,8400,84]
        # - some exports: two outputs (boxes + scores)
        if len(outputs) == 1:
            out = outputs[0]
            if out.ndim == 3 and out.shape[1] < out.shape[2]:
                out = np.transpose(out, (0, 2, 1))  # [1,C,N] -> [1,N,C]
            preds = out[0]  # [N,C]
            boxes = preds[:, :4]
            scores = preds[:, 4:]
        elif len(outputs) == 2:
            def norm(t):
                if t.ndim == 3 and t.shape[1] < t.shape[2]:
                    t = np.transpose(t, (0, 2, 1))
                return t[0] if t.ndim == 3 else t

            p1 = norm(outputs[0])
            p2 = norm(outputs[1])
            if p1.shape[1] == 4:
                boxes, scores = p1, p2
            else:
                boxes, scores = p2, p1
        else:
            raise ValueError(f"Unexpected number of outputs: {len(outputs)}")

        if debug_first and not self._debug_printed:
            print("\nDEBUG (First Inference):")
            print(f"  boxes: shape={boxes.shape}, min={boxes.min():.6f}, max={boxes.max():.6f}, mean={boxes.mean():.6f}")
            print(f"  scores: shape={scores.shape}, min={scores.min():.6f}, max={scores.max():.6f}, mean={scores.mean():.6f}")
            self._debug_printed = True

        return postprocess_yolo_like(
            boxes,
            scores,
            meta,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
            input_size=self.input_size,
        )


def _mean_precision_all(coco_eval: COCOeval) -> float:
    """
    Compute mean precision over IoU/Recall/Classes for:
      area = all (idx 0), maxDets = 100 (idx 2)
    """
    p = coco_eval.eval.get("precision", None)
    if p is None:
        return 0.0
    p = p[:, :, :, 0, 2]  # [IoU, Recall, K]
    p = p[p > -1]
    return float(np.mean(p)) if p.size else 0.0


def evaluate_model(model_path, dataset, model_name, input_size=(640, 640), conf_threshold=0.25,
                   iou_threshold=0.6, num_threads=4, disable_default_delegates=False,
                   float_input_range="0-1", debug_first=False):
    print(f"\n  Loading model from {model_path}...")

    detector = LiteRTDetector(
        model_path=str(model_path),
        input_size=input_size,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        num_threads=num_threads,
        disable_default_delegates=disable_default_delegates,
    )

    print(f"  Running evaluation on {len(dataset)} images with conf_threshold={conf_threshold}...")
    results = []

    for sample in tqdm(dataset.samples, desc=f"Evaluating {model_name}"):
        image_id = sample["image_id"]
        image = cv2.imread(sample["image_path"])
        if image is None:
            continue

        dets = detector.predict(image, float_input_range=float_input_range, debug_first=debug_first)

        for d in dets:
            results.append(
                {
                    "image_id": int(image_id),
                    "category_id": int(d["category_id"]),
                    "bbox": [float(x) for x in d["bbox"]],
                    "score": float(d["score"]),
                }
            )

    print("\n  Computing COCO metrics...")
    coco_gt = dataset.coco

    if len(results) == 0:
        print("  WARNING: No detections found!")
        return {"map_50": 0.0, "map_50_95": 0.0, "precision": 0.0, "recall": 0.0}

    coco_dt = coco_gt.loadRes(results)
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.params.imgIds = sorted({r["image_id"] for r in results})
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    metrics = {
        "map_50_95": float(coco_eval.stats[0]),
        "map_50": float(coco_eval.stats[1]),
        "precision": _mean_precision_all(coco_eval),
        "recall": float(coco_eval.stats[8]),  # AR@100
    }
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Benchmark LiteRT models on COCO val2017 (conf default 0.25)")
    parser.add_argument("--dataset-root", type=str, default="datasets/coco_val", help="COCO dataset root")
    parser.add_argument("--annotation-file", type=str, default="annotations/instances_val2017.json")
    parser.add_argument("--images-dir", type=str, default="val2017")
    parser.add_argument("--limit", type=int, default=2000, help="Limit number of images (random sample)")
    parser.add_argument("--output", type=str, default="results_litert_conf025.json")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.6, help="NMS IoU threshold")
    parser.add_argument("--threads", type=int, default=4, help="Interpreter threads")
    parser.add_argument(
        "--disable-default-delegates",
        action="store_true",
        help="Force disable default delegates (like XNNPACK) using BUILTIN_WITHOUT_DEFAULT_DELEGATES.",
    )
    parser.add_argument(
        "--float-input-range",
        choices=["0-1", "0-255"],
        default="0-1",
        help="For float32 input models: whether the model expects [0..1] or [0..255].",
    )
    parser.add_argument("--debug-first", action="store_true", help="Print basic stats for first inference")
    args = parser.parse_args()

    print(f"Loading COCO dataset from {args.dataset_root}...")
    dataset = COCODataset(
        root_path=args.dataset_root,
        annotation_file=args.annotation_file,
        images_dir=args.images_dir,
    )
    dataset.load()

    if args.limit and args.limit < len(dataset.samples):
        import random
        random.seed(42)
        dataset.samples = random.sample(dataset.samples, args.limit)
        print(f"Limited to {args.limit} random images (seed=42)")

    print(f"Dataset loaded: {len(dataset)} images")

    models = [

        ("yolo12s_int8", "int8_models/yolo12s_int8.tflite", (640, 640)),

        ("yolo8s_int8", "int8_models/yolov8s_int8.tflite", (640, 640)),
    ]

    results = {}

    for i, (model_name, model_path, input_size) in enumerate(models, 1):
        print(f"\n{'=' * 60}")
        print(f"[{i}/{len(models)}] Testing: {model_name} @ {input_size[0]}x{input_size[1]}")
        print(f"{'=' * 60}")

        full_path = Path(model_path)
        if not full_path.exists():
            print(f"  Model file not found: {full_path}")
            results[model_name] = {"error": f"Model file not found: {full_path}", "timestamp": datetime.now().isoformat()}
            continue

        try:
            metrics = evaluate_model(
                full_path,
                dataset,
                model_name,
                input_size=input_size,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                num_threads=args.threads,
                disable_default_delegates=args.disable_default_delegates,
                float_input_range=args.float_input_range,
                debug_first=args.debug_first,
            )
            metrics["resolution"] = f"{input_size[0]}x{input_size[1]}"
            metrics["timestamp"] = datetime.now().isoformat()
            metrics["runtime"] = "ai_edge_litert"
            metrics["conf_threshold"] = float(args.conf)
            metrics["iou_threshold"] = float(args.iou)
            metrics["threads"] = int(args.threads)

            print(f"\n  Results for {model_name}:")
            print(f"    mAP@0.5: {metrics['map_50']:.4f}")
            print(f"    mAP@0.5:0.95: {metrics['map_50_95']:.4f}")
            print(f"    Mean Precision: {metrics['precision']:.4f}")
            print(f"    Recall (AR@100): {metrics['recall']:.4f}")

            results[model_name] = metrics

        except Exception as e:
            print(f"\n  Failed to benchmark {model_name}: {e}")
            import traceback
            traceback.print_exc()
            results[model_name] = {"error": str(e), "timestamp": datetime.now().isoformat()}

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Results saved to {output_path}")
    print(f"{'=' * 60}\n")

    print("Summary:")
    for model_name, metrics in results.items():
        if "error" in metrics:
            print(f"  {model_name}: ERROR - {metrics['error']}")
        else:
            print(f"  {model_name}: mAP@0.5={metrics['map_50']:.4f}, mAP@0.5:0.95={metrics['map_50_95']:.4f}")


if __name__ == "__main__":
    main()
