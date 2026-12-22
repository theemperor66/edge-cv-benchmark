#!/usr/bin/env python3
"""Paired subset bootstrap of mAP differences + missing per-model CIs (revision Issues 6a/6b).

Why
  The thesis compares quantisation arms (FP32 vs INT8, PTQ vs QAT, YOLO26s vs YOLOv8s)
  by checking whether one point estimate lies inside another arm's *marginal* CI.
  That ignores the strong positive correlation between arms evaluated on the same
  2000 images. The correct test is a *paired* bootstrap: the SAME resampled image
  multiset is applied to both arms in every replicate and the difference is
  recorded. This script does exactly that.

What is reused unchanged (no new estimator)
  * subset:     COCO val2017, first 2000 images in annotation order
                (COCODataset.load(max_images=2000)), identical to the existing
                Stage-1/Stage-2 bootstrap CIs (results/bootstrap_map_ci/*.json);
  * evaluator:  src.evaluation.accuracy.AccuracyEvaluator (101-point COCO-style AP),
                via precompute_labels()/map_from_weights() imported verbatim from
                bsc-cv/scripts/bootstrap_map_ci.py (self-check |d| < 1e-4 enforced);
  * detectors:  bootstrap_map_ci.make_detector() (faithful create_detector replica);
  * resampling: numpy default_rng(42), B = 1000, rng.integers(0, n, n) per replicate,
                i.e. the identical draw sequence as bootstrap_ci(). Every marginal CI
                computed here must therefore reproduce the stored per-model CI exactly
                (checked in `analyze`, reported as `marginal_ci_matches_stored`).

Hardware boundary: accuracy only (hardware-independent), computed off-device.
No latency/energy value is touched.

Usage (each arm in the venv that owns its toolchain; one arm per process):
  BSC=~/code/bsc-cv
  $BSC/venv_py311/bin/python  scripts/revision/paired_bootstrap_map.py infer --arm yolov8s_fp32_onnx
  $BSC/venv_py311/bin/python  scripts/revision/paired_bootstrap_map.py infer --arm yolov8s_ptq_int8
  $BSC/venv_yolo26/bin/python scripts/revision/paired_bootstrap_map.py infer --arm yolo26s_fp32_c001
  ...
  $BSC/venv_py311/bin/python  scripts/revision/paired_bootstrap_map.py boot --arm <arm>   (per arm, parallel OK:
                               identical seed => identical resampled image sets across processes)
  $BSC/venv_py311/bin/python  scripts/revision/paired_bootstrap_map.py analyze
Outputs
  detections : $BSC/results/revision_detections/<arm>.npz  (+ <arm>.meta.json)
  summary    : stages_experiments/revision/paired_bootstrap_map.json   (thesis repo)
"""
import os, sys, json, time, datetime, argparse, importlib.util as ilu
from collections import namedtuple
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
THESIS = os.environ.get("THESIS_ROOT", os.path.join(REPO, "results", "reference"))
CODE = os.path.expanduser(os.environ.get("BSC_CV_ROOT", "~/code/bsc-cv"))
DET_DIR = os.path.join(CODE, "results", "revision_detections")
OUT_JSON = os.path.join(THESIS, "stages_experiments", "revision", "paired_bootstrap_map.json")
S1 = os.path.join(THESIS, "stages_experiments", "stage1_baseline_models")
SUBSET, N_BOOT, SEED, CI = 2000, 1000, 42, (2.5, 97.5)

os.environ.setdefault("USE_TF", "0"); os.environ.setdefault("USE_FLAX", "0")
_spec = ilu.spec_from_file_location("bootstrap_map_ci", os.path.join(CODE, "scripts", "bootstrap_map_ci.py"))
bm = ilu.module_from_spec(_spec); _spec.loader.exec_module(bm)      # chdir(CODE), src.models stub
os.chdir(CODE)

def log(*a): print(f"[{datetime.datetime.now():%H:%M:%S}]", *a, flush=True)

def _ref(path, key):
    try: return float(json.load(open(path))[key])
    except Exception: return None

# arm -> (description, reference point for the fidelity gate, source of the reference)
ARMS = {
  "yolov8s_fp32_onnx": ("YOLOv8s FP32 (ONNX), decode identical to INT8 arms (letterbox, conf 0.001, NMS-IoU 0.6)", None, None),
  "yolov8s_ptq_int8":  ("YOLOv8s INT8 PTQ (TFLite, float I/O)", "bootmap_yolov8s_ptq_int8.json", "point_map_50_95"),
  "yolov8s_qat_int8":  ("YOLOv8s INT8 QAT Route B (TFLite, float I/O)", "bootmap_yolov8s_qat_int8.json", "point_map_50_95"),
  "yolo26n_int8":      ("YOLO26n INT8 PTQ (TFLite, float I/O)", "bootmap_yolo26n_int8.json", "point_map_50_95"),
  "yolo26s_int8":      ("YOLO26s INT8 PTQ (TFLite, float I/O)", "bootmap_yolo26s_int8.json", "point_map_50_95"),
  "yolo26n_fp32_c001": ("YOLO26n FP32 (Ultralytics, conf 0.001) = thesis FP32 reference", "@yolo26_conf001:yolo26n", None),
  "yolo26s_fp32_c001": ("YOLO26s FP32 (Ultralytics, conf 0.001) = thesis FP32 reference", "@yolo26_conf001:yolo26s", None),
  "yolov8s_fp32_litert": ("YOLOv8s FP32 (LiteRT, Pi session 22 Dec), decode identical to INT8 arms", None, None),
  "yolo26n_fp32_litert": ("YOLO26n FP32 (LiteRT, 84x8400 head as in the INT8 file), decode identical to INT8 arms", None, None),
  "yolo26s_fp32_litert": ("YOLO26s FP32 (LiteRT, 84x8400 head as in the INT8 file), decode identical to INT8 arms", None, None),
  "yolov8n":           ("YOLOv8n FP32 Stage 1 (conf 0.25)", "bootmap_yolov8n.json", "point_map_50_95"),
  "yolov8s":           ("YOLOv8s FP32 Stage 1 (conf 0.25)", "bootmap_yolov8s.json", "point_map_50_95"),
  "yolo12n":           ("YOLO12n FP32 Stage 1 (conf 0.25)", "bootmap_yolo12n.json", "point_map_50_95"),
  "yolo12s":           ("YOLO12s FP32 Stage 1 (conf 0.25)", "bootmap_yolo12s.json", "point_map_50_95"),
  "vitdet_b":          ("ViTDet-B FP32 Stage 1 (conf 0.25, ResizeShortestEdge 512/512 as create_detector)", "@acc:vitdet_b", None),
  "yolo_nas_s":        ("YOLO-NAS S FP32 Stage 1 (conf 0.25)", "@acc:yolo_nas_s", None),
}
# (label, arm_a, arm_b): Delta = mAP(a) - mAP(b) on identical resampled image sets
PAIRS = [
  ("YOLOv8s FP32 - INT8-PTQ (identical decode)", "yolov8s_fp32_onnx", "yolov8s_ptq_int8"),
  ("YOLOv8s PTQ - QAT",                          "yolov8s_ptq_int8",  "yolov8s_qat_int8"),
  ("YOLOv8s FP32 - INT8-QAT (identical decode)", "yolov8s_fp32_onnx", "yolov8s_qat_int8"),
  ("YOLO26s-PTQ - YOLOv8s-PTQ",                  "yolo26s_int8",      "yolov8s_ptq_int8"),
  ("YOLO26n FP32 - INT8-PTQ",                    "yolo26n_fp32_c001", "yolo26n_int8"),
  ("YOLO26s FP32 - INT8-PTQ",                    "yolo26s_fp32_c001", "yolo26s_int8"),
  ("YOLOv8s FP32-LiteRT - INT8-PTQ",             "yolov8s_fp32_litert", "yolov8s_ptq_int8"),
  ("YOLO26n FP32-LiteRT - INT8-PTQ",             "yolo26n_fp32_litert", "yolo26n_int8"),
  ("YOLO26s FP32-LiteRT - INT8-PTQ",             "yolo26s_fp32_litert", "yolo26s_int8"),
  ("YOLO12n - YOLOv8n (Stage 1)",                "yolo12n",           "yolov8n"),
  ("YOLO12s - YOLOv8s (Stage 1)",                "yolo12s",           "yolov8s"),
]

def reference(arm):
    src = ARMS[arm][1]
    if src is None: return None
    if src.startswith("@yolo26_conf001:"):
        return float(json.load(open(os.path.join(CODE, "results", "yolo26_conf001.json")))[src.split(":")[1]]["map_50_95"])
    if src.startswith("@acc:"):
        return float(json.load(open(os.path.join(S1, "accuracy_results_val.json")))[src.split(":")[1]]["map_50_95"])
    return _ref(os.path.join(S1, src), ARMS[arm][2])

class _ONNXAdapter:
    """FP32 ONNX through the SAME letterbox/decode/NMS as the INT8 TFLite adapter."""
    def __init__(self, onnx_path):
        p = os.path.join(CODE, "scripts", "benchmark_tflite_int8_accuracy.py")
        s = ilu.spec_from_file_location("_bench_int8_onnx", p); m = ilu.module_from_spec(s); s.loader.exec_module(m)
        self._det = m.ONNXDetector(onnx_path, conf_threshold=0.001, iou_threshold=0.6)
        self._inv = {int(c): i for i, c in enumerate(m.COCO80_TO_91)}
        from src.evaluation.accuracy import AccuracyEvaluator  # noqa: F401 (import check)
        self._D = namedtuple("Det", "class_id confidence bbox")
    def load(self): pass
    def predict(self, image):
        out = []
        for d in self._det.predict(image):
            x, y, w, h = d["bbox"]
            cid = self._inv.get(int(d["category_id"]), int(d["category_id"]) - 1)
            out.append(self._D(int(cid), float(d["score"]), (float(x), float(y), float(x + w), float(y + h))))
        return out

def build(arm):
    if arm == "yolov8s_fp32_onnx":
        return _ONNXAdapter(os.path.join(CODE, "yolov8s.onnx"))
    if arm.endswith("_fp32_litert"):
        return bm._INT8TFLiteAdapter(os.path.join(CODE, "int8_models", arm.split("_")[0] + "_tflite.tflite"))
    if arm in ("yolo26n_fp32_c001", "yolo26s_fp32_c001"):
        Y = __import__("src.models.yolo", fromlist=["*"]).YOLODetector
        return Y(model_name=arm.split("_")[0], variant="fp32", confidence_threshold=0.001, iou_threshold=0.6)
    det = bm.make_detector(arm)
    if arm == "vitdet_b":
        det.set_input_size(512, 512)          # create_detector: MODEL_CONFIGS['vitdet_b'] = (512, 512)
    return det

def load_subset():
    ds = bm.COCODataset(root_path="datasets/coco_val"); ds.load(max_images=SUBSET)
    return ds

def infer(arm):
    os.makedirs(DET_DIR, exist_ok=True)
    ds = load_subset(); det = build(arm); det.load()
    idx, cls, conf, box = [], [], [], []
    ev = bm.AccuracyEvaluator(score_threshold=0.001); t0 = time.time()
    for i, (sample, image) in enumerate(ds.iter_images(resize_to=None)):
        preds = det.predict(image)
        ev.add_predictions(image_id=sample.image_id, predictions=preds, ground_truths=sample.annotations)
        for p in preds:
            idx.append(i); cls.append(int(p.class_id)); conf.append(float(p.confidence)); box.append(tuple(map(float, p.bbox)))
        if (i + 1) % 250 == 0: log(f"{arm}: {i+1}/{len(ds)} ({(time.time()-t0)/(i+1)*1000:.0f} ms/img)")
    pt = ev.compute_metrics()
    np.savez_compressed(os.path.join(DET_DIR, f"{arm}.npz"), img_idx=np.asarray(idx, np.int32),
                        cls=np.asarray(cls, np.int32), conf=np.asarray(conf, np.float64),
                        box=np.asarray(box, np.float64).reshape(-1, 4),
                        image_ids=np.asarray([s.image_id for s in ds.samples]))
    ref = reference(arm)
    meta = dict(arm=arm, desc=ARMS[arm][0], n_images=len(ds), n_pred=len(idx),
                point_map_50_95=round(pt.map_50_95, 6), point_map_50=round(pt.map_50, 6),
                reference=ref, abs_diff_to_reference=(None if ref is None else round(abs(pt.map_50_95 - ref), 6)),
                secs=round(time.time() - t0, 1), timestamp=datetime.datetime.now().isoformat())
    json.dump(meta, open(os.path.join(DET_DIR, f"{arm}.meta.json"), "w"), indent=2)
    log("DONE", json.dumps(meta))

def stored_for(arm, ds):
    z = np.load(os.path.join(DET_DIR, f"{arm}.npz"), allow_pickle=False)
    assert list(z["image_ids"]) == [s.image_id for s in ds.samples], "subset mismatch"
    D = namedtuple("Det", "class_id confidence bbox")
    per = [[] for _ in ds.samples]
    for i, c, s, b in zip(z["img_idx"], z["cls"], z["conf"], z["box"]):
        per[int(i)].append(D(int(c), float(s), tuple(float(v) for v in b)))
    return [(smp.image_id, per[k], smp.annotations) for k, smp in enumerate(ds.samples)]

def _prep(arm, ds):
    stored = stored_for(arm, ds)
    ev = bm.AccuracyEvaluator(score_threshold=0.001)
    for iid, preds, gts in stored: ev.add_predictions(image_id=iid, predictions=preds, ground_truths=gts)
    point = ev.compute_metrics().map_50_95
    classes, per_cls, n = bm.precompute_labels(stored, score_thr=0.001)
    fast = bm.map_from_weights(classes, per_cls, np.ones(n))
    assert abs(fast - point) < 1e-4, f"{arm}: fast path not faithful ({fast} vs {point})"
    return classes, per_cls, n, point, fast

def boot(arm):
    """Replicates for one arm. The weight sequence depends only on (SEED, n), so arms bootstrapped in
    separate processes share IDENTICAL resampled image multisets -> valid paired differences."""
    ds = load_subset()
    classes, per_cls, n, point, fast = _prep(arm, ds)
    rng = np.random.default_rng(SEED); bo = np.empty(N_BOOT)
    for b in range(N_BOOT):
        w = np.bincount(rng.integers(0, n, size=n), minlength=n).astype(np.float64)
        bo[b] = bm.map_from_weights(classes, per_cls, w)
        if (b + 1) % 200 == 0: log(f"{arm}: bootstrap {b+1}/{N_BOOT}")
    np.savez_compressed(os.path.join(DET_DIR, f"{arm}.boot.npz"), boots=bo, point=point, fast=fast, seed=SEED, n_boot=N_BOOT)
    log(f"{arm}: point={point:.4f} CI=[{np.percentile(bo, 2.5):.4f}; {np.percentile(bo, 97.5):.4f}]")

def analyze():
    arms = [a for a in ARMS if os.path.exists(os.path.join(DET_DIR, f"{a}.boot.npz"))]
    log("arms with replicates:", arms)
    res = {"generated": datetime.datetime.now().isoformat(), "script": "scripts/revision/paired_bootstrap_map.py",
           "subset": f"COCO val2017 first-{SUBSET} (annotation order)", "n_boot": N_BOOT, "seed": SEED,
           "ci": "percentile 2.5/97.5", "arms": {}, "pairs": []}
    boots, points = {}, {}
    for a in arms:
        z = np.load(os.path.join(DET_DIR, f"{a}.boot.npz"))
        boots[a], points[a] = z["boots"], float(z["point"])
    for a in arms:
        pt, bo = points[a], boots[a]
        lo, hi = np.percentile(bo, CI)
        stored_ci = None
        src = ARMS[a][1]
        if src and src.endswith(".json") and os.path.exists(os.path.join(S1, src)):
            j = json.load(open(os.path.join(S1, src))); stored_ci = [j["ci_lower"], j["ci_upper"]]
        meta_p = os.path.join(DET_DIR, f"{a}.meta.json")
        meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
        ref = reference(a)
        res["arms"][a] = dict(desc=ARMS[a][0], point=round(pt, 4), ci=[round(lo, 4), round(hi, 4)],
                              boot_mean=round(float(bo.mean()), 4), boot_sd=round(float(bo.std(ddof=1)), 4),
                              boot_mean_minus_point=round(float(bo.mean()) - pt, 4),
                              reference=ref, abs_diff_to_reference=None if ref is None else round(abs(pt - ref), 4),
                              stored_ci=stored_ci,
                              marginal_ci_matches_stored=None if stored_ci is None else
                                  bool(abs(round(lo, 4) - stored_ci[0]) <= 1e-4 and abs(round(hi, 4) - stored_ci[1]) <= 1e-4),
                              n_pred=meta.get("n_pred"), infer_secs=meta.get("secs"))
    for label, a, b_ in PAIRS:
        if a not in boots or b_ not in boots: continue
        d = boots[a] - boots[b_]; dpt = points[a] - points[b_]
        lo, hi = np.percentile(d, CI)
        res["pairs"].append(dict(label=label, a=a, b=b_, delta_point=round(dpt, 4), ci=[round(lo, 4), round(hi, 4)],
                                 boot_mean=round(float(d.mean()), 4), boot_sd=round(float(d.std(ddof=1)), 4),
                                 share_delta_le_0=round(float((d <= 0).mean()), 4),
                                 ci_excludes_0=bool(lo > 0 or hi < 0),
                                 corr_ab=round(float(np.corrcoef(boots[a], boots[b_])[0, 1]), 3)))
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    json.dump(res, open(OUT_JSON, "w"), indent=2)
    log("wrote", OUT_JSON)
    for k, v in res["arms"].items(): log(k, v["point"], v["ci"], "stored", v["stored_ci"], "match", v["marginal_ci_matches_stored"])
    for p in res["pairs"]: log(p)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("infer"); s.add_argument("--arm", required=True, choices=list(ARMS))
    s2 = sub.add_parser("boot"); s2.add_argument("--arm", required=True, choices=list(ARMS))
    sub.add_parser("analyze")
    a = ap.parse_args()
    {"infer": lambda: infer(a.arm), "boot": lambda: boot(a.arm), "analyze": analyze}[a.cmd]()
