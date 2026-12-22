#!/usr/bin/env python3
"""
Literature-comparison re-evaluation: Stage-1 mAP at the COCO literature
configuration (conf=0.001) on the SAME fixed 2000-image subset.

Why: the thesis Stage-1 uses the deployment-realistic conf=0.25 (create_detector
default; MobileViTv2 0.01). Published COCO mAP integrates the full PR curve
(conf~=0.001). To turn the subset from a vulnerability into a *validated* proxy
we measure, per model, mAP@[.5:.95] and mAP@.5 at conf=0.001 (literature config)
AND re-confirm the conf=0.25 deployment value (fidelity gate vs the original
stage-1 accuracy_results_val.json). Accuracy is hardware-independent -> valid
off-Pi; latency/energy of the thesis are untouched.

Faithful + resumable: identical fixed subset, identical evaluator, detectors
constructed exactly as create_detector (proven make_detector from
bootstrap_map_ci.py) but with confidence_threshold forced to 0.001 so the full
PR curve reaches the evaluator. One model per run (subprocess-isolated).
"""
import os, sys, json, time, datetime, argparse, importlib.util as _ilu
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT); os.chdir(ROOT)
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
try:
    import certifi as _cf
    os.environ.setdefault("SSL_CERT_FILE", _cf.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", _cf.where())
except Exception:
    pass
# Load detector modules from edgebench/models without running the package
# __init__ (model_factory -> litert/TensorFlow); same isolation as bootstrap_map_ci.py.
_MODELS_PKG = "_edgebench_detectors"
_spec = _ilu.spec_from_loader(_MODELS_PKG, loader=None, is_package=True)
_m = _ilu.module_from_spec(_spec); _m.__path__ = [os.path.join(ROOT, "edgebench", "models")]
sys.modules[_MODELS_PKG] = _m

from edgebench.evaluation.dataset import COCODataset
from edgebench.evaluation.accuracy import AccuracyEvaluator

SUBSET = 2000
LIT_CONF = 0.001          # COCO literature evaluation threshold
DEPLOY_CONF = 0.25        # thesis deployment threshold (mobilevit: 0.01)
FID_TOL = 0.030
OUT_DIR = os.path.join(ROOT, "results", "litcompare")
THESIS_ART = "results/stage1"
BASELINE_JSON = os.path.join(THESIS_ART, "accuracy_results_val.json")

def log(*a): print(f"[{datetime.datetime.now():%H:%M:%S}]", *a, flush=True)

def make_detector(name):
    """Faithful create_detector replica (identical to bootstrap_map_ci.py)."""
    def imp(mod):
        return __import__(f"{_MODELS_PKG}.{mod}", fromlist=["*"])
    if name in ("yolov5n", "yolov5s"):
        return imp("yolo").YOLOv5Detector(variant="fp32", size=name[-1])
    if name in ("yolov8n", "yolov8s"):
        return imp("yolo").YOLOv8Detector(variant="fp32", size=name[-1])
    if name in ("yolo12n", "yolo12s"):
        return imp("yolo").YOLODetector(model_name=name, variant="fp32")
    if name == "mobilenetv3_ssd":
        return imp("mobilenet_ssd").MobileNetSSDDetector(variant="fp32", confidence_threshold=0.25)
    if name == "detr":
        return imp("detr").DETRDetector(variant="fp32", confidence_threshold=0.25)
    if name.startswith("mobilevitv2_ssd"):
        w = float(name.split("_")[-1])
        return imp("mobilevitv2_ssd").MobileViTv2SSDDetector(
            variant="fp32", width_multiplier=w, confidence_threshold=min(0.25, 0.01))
    if name == "yolo_nas_s":
        return imp("yolo_nas").YOLONASDetector(variant="fp32", size="s", confidence_threshold=0.25)
    if name.startswith("rtdetr"):
        return imp("rtdetr").RTDETRDetector(variant="fp32", size=name.split("_")[-1], confidence_threshold=0.25)
    if name.startswith("vitdet_"):
        return imp("vitdet").ViTDetDetector(variant="fp32", size=name.split("_")[-1], confidence_threshold=0.25)
    raise ValueError(name)

def map_at(stored, conf):
    ev = AccuracyEvaluator(score_threshold=conf)
    for iid, preds, gts in stored:
        ev.add_predictions(image_id=iid, predictions=preds, ground_truths=gts)
    r = ev.compute_metrics()
    return round(r.map_50_95, 4), round(r.map_50, 4)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
    name = ap.parse_args().model
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"{name}.json")
    if os.path.exists(out):
        log(f"{name}: already done; skip"); return

    base = json.load(open(BASELINE_JSON))
    if name not in base:
        log(f"{name}: not in accuracy_results_val.json -> no fidelity gate; abort"); return
    exp_map = base[name]["map_50_95"]
    # MobileViTv2 thesis baseline is the conf=0.01 operating point
    gate_conf = 0.01 if name.startswith("mobilevitv2") else DEPLOY_CONF

    log(f"=== {name}: COCO subset ({SUBSET}) ===")
    ds = COCODataset(root_path="datasets/coco_val"); ds.load(max_images=SUBSET)

    log(f"  build detector (create_detector replica), force conf={LIT_CONF}")
    det = make_detector(name)
    det.confidence_threshold = LIT_CONF      # full PR curve reaches evaluator
    det.load()

    stored = []; t0 = time.time()
    for i, (sample, image) in enumerate(ds.iter_images(resize_to=None), 1):
        stored.append((sample.image_id, det.predict(image), sample.annotations))
        if i % 250 == 0:
            log(f"  {i}/{len(ds)} ({(time.time()-t0)/i*1000:.0f} ms/img)")
    log(f"  inference done: {len(stored)} imgs in {time.time()-t0:.0f}s")

    lit_5095, lit_50 = map_at(stored, LIT_CONF)             # literature config
    g_5095, g_50 = map_at(stored, gate_conf)                # deployment / gate
    fidelity_ok = abs(g_5095 - exp_map) < FID_TOL
    log(f"  mAP@[.5:.95]  conf={LIT_CONF}: {lit_5095:.4f}   (mAP@.5={lit_50:.4f})")
    log(f"  mAP@[.5:.95]  conf={gate_conf} (deploy/gate): {g_5095:.4f}  "
        f"baseline={exp_map:.4f}  -> fidelity {'OK' if fidelity_ok else 'MISMATCH'}")
    log(f"  threshold-induced shift (lit - deploy) = {lit_5095 - g_5095:+.4f}")

    res = dict(model=name, subset_images=len(stored),
               map_50_95_lit_conf0001=lit_5095, map_50_lit_conf0001=lit_50,
               map_50_95_deploy=g_5095, map_50_deploy=g_50,
               deploy_conf=gate_conf, baseline_map_50_95=exp_map,
               fidelity_ok=bool(fidelity_ok), fidelity_tol=FID_TOL,
               threshold_shift=round(lit_5095 - g_5095, 4),
               timestamp=datetime.datetime.now().isoformat())
    json.dump(res, open(out, "w"), indent=2)
    try:
        import shutil
        shutil.copy(out, os.path.join(THESIS_ART, f"litcmp_{name}.json"))
    except Exception as e:
        log(f"  (copy to thesis art failed: {e})")
    log(f"  DONE -> {out}")

if __name__ == "__main__":
    main()
