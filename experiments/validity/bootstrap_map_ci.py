#!/usr/bin/env python3
"""
Bootstrap 95% CI for mAP@[.5:.95] on the fixed 2000-image COCO subset.

A percentile bootstrap over the 2000 images quantifies the subset-sampling
uncertainty. Accuracy is hardware-independent -> valid on the Mac (latency/energy
in the thesis stay the Pi values, untouched).

Faithfulness (non-negotiable; mirrors recalibrate_mobilevit_accuracy.py):
  * SAME fixed 2000-image subset (COCODataset.load(max_images=2000)).
  * SAME evaluator (edgebench.evaluation.accuracy.AccuracyEvaluator) and SAME
    detector classes, constructed exactly as edgebench.models.model_factory
    .create_detector would (per-model branch replicated -- model_factory itself
    is NOT imported because its eager sibling chain transitively loads LiteRT/
    TensorFlow, whose protobuf C++ static initializer deadlocks on macOS ARM64).
  * Per-model FIDELITY GATE: recomputed point mAP@[.5:.95] must match the
    original stage-1 accuracy_results_val.json within tol; else the model is
    marked NOT-faithful and its CI is NOT used (no fabrication).

Robustness: one model per run (subprocess-isolated by the launcher), resumable
(skips models whose out JSON already exists), so a slow/broken model never
blocks the rest.
"""
import os, sys, json, time, datetime, argparse, importlib.util as _ilu, types
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); os.chdir(ROOT)

# ---- import isolation: load detector modules straight from edgebench/models
# WITHOUT running edgebench.models.__init__, which eagerly imports model_factory
# -> litert -> TensorFlow (its protobuf static initializer can deadlock on macOS
# ARM64) and also pulls optional heavy deps (mmcv). A synthetic package rooted at
# the real edgebench/models directory lets each module's relative imports
# (from .base ...) resolve while only the requested detector is loaded.
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
# fix macOS Python SSL "CERTIFICATE_VERIFY_FAILED" for any weight auto-download
try:
    import certifi as _cf
    os.environ.setdefault("SSL_CERT_FILE", _cf.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", _cf.where())
except Exception:
    pass
_MODELS_PKG = "_edgebench_detectors"
_spec = _ilu.spec_from_loader(_MODELS_PKG, loader=None, is_package=True)
_m = _ilu.module_from_spec(_spec); _m.__path__ = [os.path.join(ROOT, "edgebench", "models")]
sys.modules[_MODELS_PKG] = _m

from edgebench.evaluation.dataset import COCODataset
from edgebench.evaluation.accuracy import AccuracyEvaluator, compute_ap, compute_iou

IOU_THRS = [0.5 + 0.05 * i for i in range(10)]   # identical to AccuracyEvaluator

SUBSET = 2000
N_BOOT = 1000          # bootstrap resamples of the 2000 image ids (std for 95% CI)
CI = (2.5, 97.5)
SEED = 42
OUT_DIR = os.path.join(ROOT, "results", "bootstrap_map_ci")
THESIS_ART = "results/stage1"
BASELINE_JSON = os.path.join(THESIS_ART, "accuracy_results_val.json")

# thesis model -> (key in accuracy_results_val.json, fidelity tol on map_50_95)
FID_TOL = 0.030
# fast -> slow ordering so coverage accrues quickly under a wall budget
ORDER = ["yolo26n", "yolo26s", "mobilenetv3_ssd", "yolov5n", "yolov8n", "yolov5s", "yolov8s",
         "yolo12n", "yolo12s", "yolo_nas_s", "mobilevitv2_ssd_0.5",
         "mobilevitv2_ssd_1.0", "rtdetr_l", "detr", "vitdet_b"]

def log(*a): print(f"[{datetime.datetime.now():%H:%M:%S}]", *a, flush=True)

class _INT8TFLiteAdapter:
    """Bootstrap-compatible wrapper around the VALIDATED TFLite decode in
    scripts/benchmark_tflite_int8_accuracy.py (letterbox -> dequantize -> split-head
    parse -> postprocess_shared). Emits Detection objects in the evaluator's own
    convention: class_id 0-79 (inverse of COCO80_TO_91) and bbox xyxy pixel.
    Needed because LiteRTDetector.predict is incompatible with these Ultralytics
    split-head exports -- it collapsed mAP to ~0.025 vs the validated ~0.45."""
    _mod = None
    def __init__(self, tflite_path):
        if _INT8TFLiteAdapter._mod is None:
            _p = os.path.join(ROOT, "experiments", "stage2_quantization", "benchmark_tflite_int8_accuracy.py")
            _s = _ilu.spec_from_file_location("_bench_int8", _p)
            _m = _ilu.module_from_spec(_s); _s.loader.exec_module(_m)
            _INT8TFLiteAdapter._mod = _m
        m = _INT8TFLiteAdapter._mod
        self._det = m.TFLiteDetector(tflite_path, conf_threshold=0.001, iou_threshold=0.6)
        self._inv = {int(c): i for i, c in enumerate(m.COCO80_TO_91)}   # COCO-91 cat -> 0-79
        from edgebench.models.base import Detection
        self._D = Detection
    def load(self): pass
    def predict(self, image):
        out = []
        for d in self._det.predict(image):
            x, y, w, h = d["bbox"]
            cid = self._inv.get(int(d["category_id"]), int(d["category_id"]) - 1)
            out.append(self._D(class_id=int(cid), class_name="",
                               confidence=float(d["score"]),
                               bbox=(float(x), float(y), float(x + w), float(y + h))))
        return out

def make_detector(name):
    """Faithful replication of create_detector() for the 13 thesis models,
    importing ONLY the one needed detector module (no model_factory)."""
    def imp(mod):
        return __import__(f"{_MODELS_PKG}.{mod}", fromlist=["*"])
    if name in ("yolov5n", "yolov5s"):
        D = imp("yolo").YOLOv5Detector
        return D(variant="fp32", size=name[-1])
    if name in ("yolov8n", "yolov8s"):
        D = imp("yolo").YOLOv8Detector
        return D(variant="fp32", size=name[-1])
    if name in ("yolo12n", "yolo12s", "yolo26n", "yolo26s"):
        D = imp("yolo").YOLODetector
        return D(model_name=name, variant="fp32")
    # INT8 tflite arms -> wrap the VALIDATED benchmark decode (NOT LiteRTDetector, whose decode
    # is incompatible with these Ultralytics split-head exports -> mAP collapsed to ~0.025).
    INT8 = {"yolov8s_int8": "yolov8s", "yolov8s_ptq_int8": "yolov8s_ptq",
            "yolov8s_qat_int8": "yolov8s_qat", "yolo26n_int8": "yolo26n", "yolo26s_int8": "yolo26s"}
    if name in INT8:
        return _INT8TFLiteAdapter(os.path.join(ROOT, "int8_models", f"{INT8[name]}_int8.tflite"))
    if name == "mobilenetv3_ssd":
        D = imp("mobilenet_ssd").MobileNetSSDDetector
        return D(variant="fp32", confidence_threshold=0.25)
    if name == "detr":
        D = imp("detr").DETRDetector
        return D(variant="fp32", confidence_threshold=0.25)
    if name.startswith("mobilevitv2_ssd"):
        D = imp("mobilevitv2_ssd").MobileViTv2SSDDetector
        width = float(name.split("_")[-1])
        return D(variant="fp32", width_multiplier=width,
                 confidence_threshold=min(0.25, 0.01))
    if name == "yolo_nas_s":
        D = imp("yolo_nas").YOLONASDetector
        return D(variant="fp32", size="s", confidence_threshold=0.25)
    if name.startswith("rtdetr"):
        D = imp("rtdetr").RTDETRDetector
        return D(variant="fp32", size=name.split("_")[-1], confidence_threshold=0.25)
    if name.startswith("vitdet_"):
        D = imp("vitdet").ViTDetDetector
        return D(variant="fp32", size=name.split("_")[-1], confidence_threshold=0.25)
    raise ValueError(name)

def precompute_labels(stored, score_thr=0.001):
    """Replicate AccuracyEvaluator's per-(class,IoU) greedy matching EXACTLY,
    ONCE (uses the module's own compute_iou). TP/FP labels are image-local
    (a prediction can only match GTs in its own image), hence invariant under
    image resampling -> we can bootstrap by fast weighted re-aggregation."""
    from collections import defaultdict
    n_img = len(stored)
    preds_by_cls = defaultdict(list)   # cls -> list (score, img_idx, bbox)  insertion order
    gts_by_cls = defaultdict(list)     # cls -> list (img_idx, bbox)
    gtcount = {}
    for img_idx, (iid, preds, gts) in enumerate(stored):
        for p in preds:
            if p.confidence < score_thr:
                continue
            preds_by_cls[p.class_id].append((p.confidence, img_idx, p.bbox))
        for g in gts:
            if getattr(g, "is_crowd", False):
                continue
            gts_by_cls[g.class_id].append((img_idx, g.bbox))
            gc = gtcount.setdefault(g.class_id, np.zeros(n_img, dtype=np.int64))
            gc[img_idx] += 1
    classes = sorted(set(preds_by_cls) | set(gts_by_cls))
    per_cls = {}
    for c in classes:
        plist = sorted(preds_by_cls.get(c, []), key=lambda x: x[0], reverse=True)
        glist = gts_by_cls.get(c, [])
        P = len(plist)
        score = np.array([p[0] for p in plist], dtype=np.float64)
        pimg = np.array([p[1] for p in plist], dtype=np.int64) if P else np.zeros(0, np.int64)
        tp = np.zeros((len(IOU_THRS), P), dtype=np.uint8)
        if P and glist:
            g_by_img = defaultdict(list)
            for im, bb in glist:
                g_by_img[im].append(bb)
            for ti, thr in enumerate(IOU_THRS):
                used = defaultdict(set)
                for pi, (sc, im, pb) in enumerate(plist):
                    best, bgi = 0.0, -1
                    for gi, gb in enumerate(g_by_img.get(im, ())):
                        if gi in used[im]:
                            continue
                        iou = compute_iou(pb, gb)
                        if iou > best:
                            best, bgi = iou, gi
                    if best >= thr and bgi >= 0:
                        tp[ti, pi] = 1
                        used[im].add(bgi)
        per_cls[c] = dict(score=score, pimg=pimg, tp=tp,
                          gtcount=gtcount.get(c, np.zeros(n_img, dtype=np.int64)))
    return classes, per_cls, n_img

def map_from_weights(classes, per_cls, w):
    """mAP@[.5:.95] for image-multiplicity weights w (len n_img). Reproduces
    AccuracyEvaluator.compute_metrics exactly (same compute_ap, same averaging)."""
    ap_iou = np.empty(len(IOU_THRS))
    for ti in range(len(IOU_THRS)):
        aps = []
        for c in classes:
            d = per_cls[c]
            ngt = float(d["gtcount"] @ w)
            P = d["score"].shape[0]
            if ngt == 0.0 or P == 0:
                aps.append(0.0); continue
            ww = w[d["pimg"]]
            t = d["tp"][ti].astype(np.float64) * ww
            f = (1.0 - d["tp"][ti].astype(np.float64)) * ww
            tpc = np.cumsum(t); fpc = np.cumsum(f)
            den = tpc + fpc
            rec = tpc / ngt
            prec = np.where(den > 0, tpc / np.maximum(den, 1e-12), 0.0)
            aps.append(compute_ap(rec, prec))
        ap_iou[ti] = float(np.mean(aps)) if aps else 0.0
    return float(np.mean(ap_iou))

def bootstrap_ci(classes, per_cls, n_img, rng_seed=SEED):
    rng = np.random.default_rng(rng_seed)
    boots = np.empty(N_BOOT)
    for b in range(N_BOOT):
        s = rng.integers(0, n_img, size=n_img)          # resample images w/ replacement
        w = np.bincount(s, minlength=n_img).astype(np.float64)
        boots[b] = map_from_weights(classes, per_cls, w)
    return (float(np.percentile(boots, CI[0])),
            float(np.percentile(boots, CI[1])),
            float(boots.mean()), float(boots.std(ddof=1)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    name = args.model
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"{name}.json")
    if os.path.exists(out):
        log(f"{name}: already done -> {out}; skip"); return

    base = json.load(open(BASELINE_JSON))
    if name not in base:
        log(f"{name}: not in baseline JSON -> NEW model, computing without fidelity gate")
        exp_map = None
    else:
        exp_map = base[name]["map_50_95"]

    log(f"=== {name} : loading COCO subset ({SUBSET}) ===")
    ds = COCODataset(root_path="datasets/coco_val"); ds.load(max_images=SUBSET)
    log(f"  {len(ds)} images")

    log(f"  building detector (faithful create_detector replica) ...")
    det = make_detector(name); det.load()

    stored = []; t0 = time.time()
    for i, (sample, image) in enumerate(ds.iter_images(resize_to=None), 1):
        preds = det.predict(image)
        stored.append((sample.image_id, preds, sample.annotations))
        if i % 250 == 0:
            log(f"  {i}/{len(ds)} ({(time.time()-t0)/i*1000:.0f} ms/img)")
    log(f"  inference done: {len(stored)} imgs in {time.time()-t0:.0f}s")

    ev = AccuracyEvaluator(score_threshold=0.001)
    for iid, preds, gts in stored:
        ev.add_predictions(image_id=iid, predictions=preds, ground_truths=gts)
    pt = ev.compute_metrics()
    fidelity_ok = (exp_map is None) or (abs(pt.map_50_95 - exp_map) < FID_TOL)
    log(f"  point mAP={pt.map_50_95:.4f}  baseline={exp_map if exp_map is None else round(exp_map,4)}  "
        f"-> fidelity {'OK' if fidelity_ok else 'MISMATCH (CI not usable!)'}")

    # precompute once + self-validate the fast path EXACTLY reproduces
    # AccuracyEvaluator.compute_metrics (else abort -> never fabricate)
    log(f"  precomputing per-image match labels ...")
    classes, per_cls, n_img = precompute_labels(stored, score_thr=0.001)
    full = map_from_weights(classes, per_cls, np.ones(n_img, dtype=np.float64))
    selfdiff = abs(full - pt.map_50_95)
    fastpath_ok = selfdiff < 1e-4
    log(f"  fast-path self-check: fast={full:.6f} vs evaluator={pt.map_50_95:.6f} "
        f"(|d|={selfdiff:.2e}) -> {'OK' if fastpath_ok else 'MISMATCH (abort, no CI)'}")
    if not fastpath_ok:
        log(f"  {name}: fast bootstrap path not faithful -> NOT writing CI (honest)")
        return

    lo, hi, bm, bs = bootstrap_ci(classes, per_cls, n_img)
    log(f"  bootstrap mAP@[.5:.95] 95% CI [{lo:.4f}, {hi:.4f}]  "
        f"(B={N_BOOT}, mean={bm:.4f}, sd={bs:.4f})")

    res = dict(model=name, subset_images=len(stored),
               point_map_50_95=round(pt.map_50_95, 4),
               point_map_50=round(pt.map_50, 4),
               baseline_map_50_95=exp_map,
               fidelity_ok=bool(fidelity_ok), fidelity_tol=FID_TOL,
               fastpath_selfdiff=float(selfdiff),
               ci_lower=round(lo, 4), ci_upper=round(hi, 4),
               boot_mean=round(bm, 4), boot_sd=round(bs, 4),
               n_boot=N_BOOT, seed=SEED,
               timestamp=datetime.datetime.now().isoformat())
    json.dump(res, open(out, "w"), indent=2)
    try:
        import shutil
        shutil.copy(out, os.path.join(THESIS_ART, f"bootmap_{name}.json"))
    except Exception as e:
        log(f"  (copy to thesis art failed: {e})")
    log(f"  DONE -> {out}")

if __name__ == "__main__":
    main()
