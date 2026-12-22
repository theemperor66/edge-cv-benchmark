#!/usr/bin/env python3

import argparse
import contextlib
import json
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def _now_iso() -> str:
    from datetime import datetime

    return datetime.now().isoformat()


def _make_synthetic_images(width: int, height: int, count: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    images: List[np.ndarray] = []
    for _ in range(count):
        images.append(rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8))
    return images


def _maybe_load_config(config_path: str):
    try:
        from edgebench.utils import load_config

        return load_config(config_path)
    except Exception:
        return None


def _create_detector(model_name: str, variant: str, resolution: Tuple[int, int], confidence: float):
    if model_name.startswith("new_"):  # files converted on 22 Dec 2026: bench_int8/<model>_<fp32|dyn|static>.tflite
        from edgebench.models.litert import LiteRTDetector
        det = LiteRTDetector(model_name, variant="int8", confidence_threshold=confidence, iou_threshold=0.45)
        det.load(f"bench_int8/{model_name[4:]}.tflite")
        return det

    from edgebench.models import create_detector

    detector = create_detector(
        model_name,
        variant=variant,
        input_size=resolution,
        confidence_threshold=confidence,
        auto_load=True,
    )

    if hasattr(detector, "confidence_threshold"):
        try:
            setattr(detector, "confidence_threshold", confidence)
        except Exception:
            pass

    return detector


def _get_system_info() -> Dict[str, Any]:
    try:
        from edgebench.utils.system_monitor import get_system_info

        return get_system_info()
    except Exception:
        return {}


def _latency_task(args) -> Dict[str, Any]:
    import cv2

    from edgebench.utils import compute_latency_stats, SystemMonitor

    width = int(args.width)
    height = int(args.height)

    config = _maybe_load_config(args.config)

    detector = _create_detector(
        model_name=args.model,
        variant=args.variant,
        resolution=(width, height),
        confidence=args.confidence,
    )

    detector.warmup(num_iterations=int(args.warmup_iters))

    images: List[np.ndarray] = []
    if config is not None:
        dataset_images_dir = (Path(config.dataset_root) / config.images_dir).expanduser()
        if dataset_images_dir.exists() and dataset_images_dir.is_dir():
            try:
                candidates = sorted(dataset_images_dir.glob("*.jpg"))
                if not candidates:
                    candidates = sorted(dataset_images_dir.glob("*.png"))
                rng = np.random.default_rng(int(args.seed))
                if candidates:
                    pick = rng.choice(len(candidates), size=min(len(candidates), int(args.num_images)), replace=False)
                    for idx in pick:
                        img = cv2.imread(str(candidates[int(idx)]))
                        if img is None:
                            continue
                        img = cv2.resize(img, (width, height))
                        images.append(img)
            except Exception:
                images = []

    if not images:
        images = _make_synthetic_images(width, height, count=int(args.num_images), seed=int(args.seed))

    num_inferences = int(args.num_inferences)
    latencies_ms: List[float] = []

    t_start_wall = time.time()
    t_start_perf = time.perf_counter()

    with SystemMonitor(sample_interval_sec=0.5) as mon:
        for i in tqdm(range(num_inferences), file=sys.stderr, unit="inf", desc="Latency"):
            img = images[i % len(images)]
            t0 = time.perf_counter()
            detector.predict(img)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

    t_end_perf = time.perf_counter()
    t_end_wall = time.time()

    stats = compute_latency_stats(latencies_ms)
    mean_latency_ms = float(stats["mean_latency_ms"]) if latencies_ms else 0.0
    theoretical_fps = 1000.0 / mean_latency_ms if mean_latency_ms > 0 else 0.0

    sys_summary = mon.get_summary() if hasattr(mon, "get_summary") else {}

    result: Dict[str, Any] = {
        "task": "latency",
        "ok": True,
        "timestamp": _now_iso(),
        "condition": {
            "model_name": args.model,
            "variant": args.variant,
            "resolution": f"{width}x{height}",
            "confidence": float(args.confidence),
        },
        "timing": {
            "start_time_unix": float(t_start_wall),
            "end_time_unix": float(t_end_wall),
            "duration_sec": float(t_end_perf - t_start_perf),
        },
        "latency": {
            **stats,
            "theoretical_fps": float(theoretical_fps),
            "num_inferences": int(num_inferences),
        },
        "system": {
            "static": _get_system_info(),
            "summary": sys_summary,
        },
    }

    if args.emit_samples:
        result["latency"]["latencies_ms"] = [float(x) for x in latencies_ms]

    return result


def _scale_ground_truths(
    gts, scale_x: float, scale_y: float
):
    from edgebench.evaluation.dataset import GroundTruthBox

    scaled = []
    for gt in gts:
        x1, y1, x2, y2 = gt.bbox
        scaled.append(
            GroundTruthBox(
                image_id=gt.image_id,
                class_id=gt.class_id,
                class_name=gt.class_name,
                bbox=(x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y),
                area=float(gt.area) * float(scale_x * scale_y),
                is_crowd=gt.is_crowd,
            )
        )
    return scaled


def _accuracy_task(args) -> Dict[str, Any]:
    import cv2

    from edgebench.evaluation.accuracy import AccuracyEvaluator
    from edgebench.evaluation.dataset import COCODataset

    width = int(args.width)
    height = int(args.height)

    config = _maybe_load_config(args.config)
    if config is None:
        raise RuntimeError(f"Failed to load config: {args.config}")

    detector = _create_detector(
        model_name=args.model,
        variant=args.variant,
        resolution=(width, height),
        confidence=args.confidence,
    )

    dataset = COCODataset(
        root_path=config.dataset_root,
        annotation_file=config.annotation_file,
        images_dir=config.images_dir,
    )
    dataset.load(max_images=args.max_images)

    evaluator = AccuracyEvaluator()

    t_start_wall = time.time()
    t_start_perf = time.perf_counter()

    num_images = 0
    for sample in tqdm(dataset.samples, file=sys.stderr, unit="img", desc="Accuracy"):
        image = cv2.imread(sample.file_path)
        if image is None:
            continue

        orig_h, orig_w = image.shape[:2]
        if (orig_w, orig_h) != (width, height):
            resized = cv2.resize(image, (width, height))
            scale_x = width / float(orig_w)
            scale_y = height / float(orig_h)
            gts = _scale_ground_truths(sample.annotations, scale_x=scale_x, scale_y=scale_y)
        else:
            resized = image
            gts = sample.annotations

        preds = detector.predict(resized)
        evaluator.add_predictions(sample.image_id, preds, gts)
        num_images += 1

    metrics = evaluator.compute_metrics()

    t_end_perf = time.perf_counter()
    t_end_wall = time.time()

    result: Dict[str, Any] = {
        "task": "accuracy",
        "ok": True,
        "timestamp": _now_iso(),
        "condition": {
            "model_name": args.model,
            "variant": args.variant,
            "resolution": f"{width}x{height}",
            "confidence": float(args.confidence),
        },
        "timing": {
            "start_time_unix": float(t_start_wall),
            "end_time_unix": float(t_end_wall),
            "duration_sec": float(t_end_perf - t_start_perf),
        },
        "accuracy": {
            **metrics.to_dict(),
            "per_class_ap": dict(metrics.per_class_ap),
            "num_images": int(num_images),
            "num_detections": int(metrics.num_predictions),
        },
        "system": {
            "static": _get_system_info(),
        },
    }

    return result


def _apply_threads(when):
    """BENCH_THREADS=n: same intra-op thread count for both runtimes. Ultralytics sets PyTorch to cpu_count-1 (= 3 on the Pi 5) when the
    predictor is built, LiteRTDetector defaults to 4; the override therefore runs before (LiteRT) and after (PyTorch) detector creation/warm-up."""
    import os
    if when == "before":
        _two_output_fix()
    n = os.environ.get("BENCH_THREADS")
    if not n:
        return
    if when == "before":
        import edgebench.models.litert as L
        orig = L.LiteRTDetector.__init__
        def init(self, *a, **k):
            orig(self, *a, **k); self.num_threads = int(n)
        L.LiteRTDetector.__init__ = init
    else:
        import torch
        torch.set_num_threads(int(n))


def _two_output_fix():
    """Files converted on 22 Dec 2026 have two outputs, boxes [1,4,8400] and scores [1,80,8400]. LiteRTDetector transposes only the boxes; without this the
    scores would be read along the wrong axis. Files with one output are not affected."""
    import edgebench.models.litert as L
    if getattr(L.LiteRTDetector, "_two_output_fixed", False):
        return
    orig = L.LiteRTDetector._postprocess_yolo
    def post(self, outputs, meta):
        if len(outputs) == 2:
            outputs = [np.transpose(o, (0, 2, 1)) if o.ndim == 3 and o.shape[1] < o.shape[2] else o for o in outputs]
        return orig(self, outputs, meta)
    L.LiteRTDetector._postprocess_yolo = post
    L.LiteRTDetector._two_output_fixed = True


def _threads_used(detector):
    import sys
    if getattr(detector, "num_threads", None):
        return int(detector.num_threads)
    return int(sys.modules["torch"].get_num_threads()) if "torch" in sys.modules else None


def _bench_images(args, width, height):
    """Session worker 2026-12-22: pi_worker.py with corrected window timing and identical input images in both loops.

Same input for both loops: real images from $BENCH_IMAGES if set, otherwise 4 synthetic noise images."""
    import os, glob as _g, cv2
    d = os.environ.get("BENCH_IMAGES")
    if d:
        imgs = [cv2.imread(p) for p in sorted(_g.glob(os.path.join(os.path.expanduser(d), "*.jpg")))]
        if not imgs:
            raise RuntimeError(f"no images in {d}")
        return imgs
    return _make_synthetic_images(width, height, count=4, seed=int(args.seed))


def _throughput_task(args) -> Dict[str, Any]:
    from edgebench.utils import SystemMonitor

    width = int(args.width)
    height = int(args.height)

    _apply_threads("before")
    detector = _create_detector(
        model_name=args.model,
        variant=args.variant,
        resolution=(width, height),
        confidence=args.confidence,
    )

    detector.warmup(num_iterations=int(args.warmup_iters))
    _apply_threads("after")

    if bool(args.await_start):
        sys.stderr.write(f"__READY__ {time.time():.6f}\n")
        sys.stderr.flush()
        _ = sys.stdin.readline()
    elif float(args.start_delay) > 0:
        time.sleep(float(args.start_delay))

    images = _bench_images(args, width, height)

    t_start_wall = time.time()
    t_start_perf = time.perf_counter()

    latencies_ms: List[float] = []
    num_inferences = 0
    n_det = 0  # detections per image reveal a file or kernel that silently returns nothing

    with contextlib.nullcontext() as mon:  # no monitor thread: its shutdown used to be timed (0-0.5 s)
        while (time.perf_counter() - t_start_perf) < float(args.duration):
            t0 = time.perf_counter()
            d_ = detector.predict(images[num_inferences % len(images)])
            t1 = time.perf_counter()
            num_inferences += 1
            n_det += len(d_)
            if args.emit_samples:
                latencies_ms.append((t1 - t0) * 1000.0)

    t_end_perf = time.perf_counter()
    t_end_wall = time.time()

    duration_sec = float(t_end_perf - t_start_perf)
    inference_rate = float(num_inferences) / duration_sec if duration_sec > 0 else 0.0
    mean_latency_ms = (duration_sec / float(num_inferences) * 1000.0) if num_inferences > 0 else 0.0

    sys_summary = mon.get_summary() if hasattr(mon, "get_summary") else {}

    result: Dict[str, Any] = {
        "task": "throughput",
        "ok": True,
        "timestamp": _now_iso(),
        "condition": {
            "model_name": args.model,
            "variant": args.variant,
            "resolution": f"{width}x{height}",
            "confidence": float(args.confidence),
        },
        "timing": {
            "start_time_unix": float(t_start_wall),
            "end_time_unix": float(t_end_wall),
            "measurement_duration_sec": duration_sec,
        },
        "inference": {
            "threads": _threads_used(detector),
            "detections_per_image": (n_det / num_inferences) if num_inferences else None,
            "num_inferences": int(num_inferences),
            "inference_rate": float(inference_rate),
            "mean_latency_ms": float(mean_latency_ms),
        },
        "system": {
            "static": _get_system_info(),
            "summary": sys_summary,
        },
    }

    if args.emit_samples:
        result["inference"]["latencies_ms"] = [float(x) for x in latencies_ms]

    return result


def _indexing_task(args) -> Dict[str, Any]:
    """
    Detection + indexing benchmark (used for Phase 5).
    Emits __READY__ when --await-start is set so the host can start power logging.
    """
    import cv2
    from pathlib import Path
    from edgebench.indexing.detection_db import DetectionDatabase, DetectionRecord, serialize_f32
    from edgebench.models.base import COCO_CLASSES
    
    # Try to import TextEmbedder
    try:
        from edgebench.models.embedding import TextEmbedder
        EMBEDDING_AVAILABLE = True
    except ImportError:
        EMBEDDING_AVAILABLE = False

    width = int(args.width)
    height = int(args.height)
    db_path = Path(args.db_path)
    batch_size = int(args.batch_size)
    vector_dim = int(args.vector_dim)

    # Initialize embedding model if vector_dim is set
    class_embeddings = {}
    if vector_dim > 0:
        if not EMBEDDING_AVAILABLE:
            raise RuntimeError("Vector dimension > 0 but fastembed not installed/wrapper failed.")
        
        embedder = TextEmbedder() # Defaults to BAAI/bge-small-en-v1.5
        
        # Pre-compute embeddings for all classes to simulate "class-based embedding"
        print("Pre-computing class embeddings...", file=sys.stderr)
        embeddings_gen = embedder.embed(COCO_CLASSES)
        
        for name, vec in zip(COCO_CLASSES, embeddings_gen):
            # If requested dim is different, simplistic truncation/padding for BENCHMARKING purpose
            if len(vec) != vector_dim:
                if len(vec) > vector_dim:
                    vec = vec[:vector_dim]
                else:
                    vec = np.pad(vec, (0, vector_dim - len(vec)))
            
            class_embeddings[name] = serialize_f32(vec.tolist())

    if bool(args.reset_db) and db_path.exists():
        db_path.unlink()

    db = DetectionDatabase(
        str(db_path), 
        create_indices=not bool(args.disable_indices),
        vector_dim=vector_dim if vector_dim > 0 else None
    )

    _apply_threads("before")
    detector = _create_detector(
        model_name=args.model,
        variant=args.variant,
        resolution=(width, height),
        confidence=args.confidence,
    )
    detector.warmup(num_iterations=int(args.warmup_iters))
    _apply_threads("after")

    if bool(args.await_start):
        sys.stderr.write(f"__READY__ {time.time():.6f}\n")
        sys.stderr.flush()
        _ = sys.stdin.readline()

    config = _maybe_load_config(args.config)
    images = _bench_images(args, width, height)

    t_start_wall = time.time()
    t_start_perf = time.perf_counter()

    num_inferences = 0
    total_detections = 0
    latencies_ms: List[float] = []
    buffer: List[DetectionRecord] = []
    
    # Pre-generate a pool of random vectors if needed to avoid overhead during benchmarking loop
    # or generate on the fly if we want to include generation cost.
    # Usually we want to measure DB insertion cost, so let's generate on the fly but efficiently.
    rng = np.random.default_rng(int(args.seed))

    def _flush():
        nonlocal buffer
        if buffer:
            db.insert_batch(buffer)
            buffer = []

    while (time.perf_counter() - t_start_perf) < float(args.duration):
        img = images[num_inferences % len(images)]
        t0 = time.perf_counter()
        detections = detector.predict(img)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

        if not detections:
            # Synthetic detection
            class_name = COCO_CLASSES[0]
            embedding_blob = class_embeddings.get(class_name)
            
            # If we don't have embeddings (vector_dim=0) or lookup failed, embedding_blob is None
            # If vector_dim > 0 and lookup failed, we should probably warn or fallback?
            # But since we precomputed COCO_CLASSES, it should be there.
            
            buffer.append(
                DetectionRecord(
                    timestamp=time.time(),
                    model_name=args.model,
                    variant=args.variant,
                    image_id=f"synthetic_{num_inferences}",
                    class_id=0,
                    class_name=class_name,
                    confidence=0.5,
                    bbox_x1=0.1,
                    bbox_y1=0.1,
                    bbox_x2=0.9,
                    bbox_y2=0.9,
                    embedding_blob=embedding_blob,
                )
            )
            total_detections += 1
        else:
            for det in detections:
                embedding_blob = class_embeddings.get(det.class_name)
                    
                buffer.append(
                    DetectionRecord(
                        timestamp=time.time(),
                        model_name=args.model,
                        variant=args.variant,
                        image_id=f"img_{num_inferences:06d}",
                        class_id=int(det.class_id),
                        class_name=det.class_name,
                        confidence=float(det.confidence),
                        bbox_x1=float(det.bbox[0]),
                        bbox_y1=float(det.bbox[1]),
                        bbox_x2=float(det.bbox[2]),
                        bbox_y2=float(det.bbox[3]),
                        embedding_blob=embedding_blob,
                    )
                )
                total_detections += 1

        if len(buffer) >= batch_size:
            _flush()

        num_inferences += 1

    _flush()

    t_end_perf = time.perf_counter()
    t_end_wall = time.time()

    duration_sec = float(t_end_perf - t_start_perf)
    inference_rate = float(num_inferences) / duration_sec if duration_sec > 0 else 0.0
    mean_latency_ms = (duration_sec / float(num_inferences) * 1000.0) if num_inferences > 0 else 0.0
    inserts_per_sec = float(total_detections) / duration_sec if duration_sec > 0 else 0.0

    result: Dict[str, Any] = {
        "task": "indexing",
        "ok": True,
        "timestamp": _now_iso(),
        "condition": {
            "model_name": args.model,
            "variant": args.variant,
            "resolution": f"{width}x{height}",
            "confidence": float(args.confidence),
        },
        "timing": {
            "start_time_unix": float(t_start_wall),
            "end_time_unix": float(t_end_wall),
            "measurement_duration_sec": duration_sec,
        },
        "inference": {
            "threads": _threads_used(detector),
            "num_inferences": int(num_inferences),
            "inference_rate": float(inference_rate),
            "mean_latency_ms": float(mean_latency_ms),
        },
        "indexing": {
            "num_detections": int(total_detections),
            "inserts_per_sec": float(inserts_per_sec),
            "db_size_mb": float(db.get_db_size_mb()),
            "batch_size": int(batch_size),
        },
        "latency_samples_ms": [float(x) for x in latencies_ms] if bool(args.emit_samples) else [],
    }

    return result


def _queries_task(args) -> Dict[str, Any]:
    """
    Run query benchmarks (Phase 6) on an existing detection database.
    """
    from edgebench.indexing.detection_db import DetectionDatabase
    from edgebench.indexing.query_benchmark import QueryBenchmark

    vector_dim = int(args.vector_dim)
    db = DetectionDatabase(
        args.db_path, 
        create_indices=True,
        vector_dim=vector_dim if vector_dim > 0 else None
    )
    qb = QueryBenchmark(db, num_runs=int(args.num_runs))
    qb.run_all_benchmarks()

    return {
        "task": "queries",
        "ok": True,
        "timestamp": _now_iso(),
        "db_size_mb": float(db.get_db_size_mb()),
        "num_records": int(db.count_all()),
        "results": [r.to_dict() for r in qb.results],
    }


def _embedding_bench_task(args) -> Dict[str, Any]:
    """
    Benchmark text embedding generation latency.
    """
    try:
        from fastembed import TextEmbedding
    except ImportError:
        return {
            "task": "embedding_bench",
            "ok": False,
            "error": "fastembed not installed"
        }

    model_name = "BAAI/bge-small-en-v1.5"
    print(f"Loading embedding model {model_name}...", file=sys.stderr)
    t0 = time.perf_counter()
    model = TextEmbedding(model_name=model_name)
    t_load = time.perf_counter() - t0

    queries = [
        "person", "car", "red backpack", "suspicious activity", 
        "dog running in the garden", "delivery truck", "package on porch"
    ]
    
    # Warmup
    _ = list(model.embed(["warmup"]))

    latencies_ms = []
    for q in queries:
        t0 = time.perf_counter()
        _ = list(model.embed([q]))
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    stats = {
        "mean_latency_ms": float(np.mean(latencies_ms)),
        "min_latency_ms": float(np.min(latencies_ms)),
        "max_latency_ms": float(np.max(latencies_ms)),
        "model_load_sec": t_load,
    }

    return {
        "task": "embedding_bench",
        "ok": True,
        "timestamp": _now_iso(),
        "model_name": model_name,
        "results": stats,
        "samples": latencies_ms
    }


def _info_task(_args) -> Dict[str, Any]:
    return {
        "task": "info",
        "ok": True,
        "timestamp": _now_iso(),
        "system": {
            "static": _get_system_info(),
        },
    }


def _parse_args(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--task",
        required=True,
        choices=["latency", "accuracy", "throughput", "indexing", "queries", "info", "embedding_bench"],
    )

    parser.add_argument("--config", type=str, default="config/experiment_config.yaml")
    parser.add_argument("--model", type=str, default="yolov8n")
    parser.add_argument("--variant", type=str, default="fp32")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--warmup-iters", dest="warmup_iters", type=int, default=50)

    parser.add_argument("--num-images", type=int, default=50)
    parser.add_argument("--num-inferences", type=int, default=200)

    parser.add_argument("--max-images", type=int, default=None)

    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--start-delay", type=float, default=0.0)
    parser.add_argument("--await-start", action="store_true")

    parser.add_argument("--emit-samples", action="store_true")

    parser.add_argument("--db-path", type=str, default="results/detections.db")
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--vector-dim", type=int, default=0, help="Dimension of embeddings for vector search (0 to disable)")
    parser.add_argument("--reset-db", action="store_true")
    parser.add_argument("--disable-indices", action="store_true")
    parser.add_argument("--num-runs", type=int, default=50)

    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)

    try:
        with contextlib.redirect_stdout(sys.stderr):
            if args.task == "latency":
                payload = _latency_task(args)
            elif args.task == "accuracy":
                payload = _accuracy_task(args)
            elif args.task == "throughput":
                payload = _throughput_task(args)
            elif args.task == "indexing":
                payload = _indexing_task(args)
            elif args.task == "queries":
                payload = _queries_task(args)
            elif args.task == "embedding_bench":
                payload = _embedding_bench_task(args)
            elif args.task == "info":
                payload = _info_task(args)
            else:
                raise ValueError(f"Unknown task: {args.task}")

        sys.stdout.write(json.dumps(payload, ensure_ascii=False))
        sys.stdout.write("\n")
        sys.stdout.flush()
        return 0
    except Exception as e:
        error_payload = {
            "task": getattr(args, "task", None),
            "ok": False,
            "timestamp": _now_iso(),
            "error": str(e),
            "traceback": traceback.format_exc(),
        }
        sys.stdout.write(json.dumps(error_payload, ensure_ascii=False))
        sys.stdout.write("\n")
        sys.stdout.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
