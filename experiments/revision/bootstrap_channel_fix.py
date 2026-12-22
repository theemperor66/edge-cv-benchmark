#!/usr/bin/env python3
"""Percentile bootstrap (B = 1000, seed 42) for the two models with corrected colour channels (YOLO-NAS S, ViTDet-B), conf 0.25, from stored detections; no inference.
YOLO-NAS S: first 2000 val2017 ids (as the other models in tabApxBootstrapFull). ViTDet-B: random42 sample of stage 1 (four shards of 500 images)."""
import sys; sys.modules["tensorflow"] = None
import os, json, random; from collections import namedtuple
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import paired_bootstrap_map as pb, numpy as np
D = namedtuple("Det", "class_id confidence bbox")
def data(sample):
    ds = pb.bm.COCODataset(root_path="datasets/coco_val"); ds.load(); random.seed(42)
    ds.samples = random.sample(ds.samples, 2000) if sample == "random42" else ds.samples[:2000]; return ds
def dets(files, ds):
    by = {}
    for f in files:
        z = np.load(os.path.join(pb.DET_DIR, f)); ids = [int(x) for x in z["image_ids"]]
        for i in ids: assert i not in by; by[i] = []
        for i, c, s, b in zip(z["img_idx"], z["cls"], z["conf"], z["box"]): by[ids[int(i)]].append(D(int(c), float(s), tuple(map(float, b))))
    assert set(by) == {int(s.image_id) for s in ds.samples}; return by
out = {}
for name, sample, files in (("yolo_nas_s", "first2000", ["yolo_nas_s_fixedrgb_first2000.npz"]), ("vitdet_b", "random42", [f"vitdet_b_rgb_random42_c0.25_n2000_s{k}.npz" for k in range(4)])):
    ds = data(sample); by = dets(files, ds); stored = [(s.image_id, by[int(s.image_id)], s.annotations) for s in ds.samples]
    ev = pb.bm.AccuracyEvaluator(score_threshold=0.001)
    for iid, p, g in stored: ev.add_predictions(image_id=iid, predictions=p, ground_truths=g)
    point = ev.compute_metrics().map_50_95; classes, per_cls, n = pb.bm.precompute_labels(stored, score_thr=0.001)
    fast = pb.bm.map_from_weights(classes, per_cls, np.ones(n)); assert abs(fast - point) < 1e-4
    rng = np.random.default_rng(pb.SEED); bo = np.array([pb.bm.map_from_weights(classes, per_cls, np.bincount(rng.integers(0, n, size=n), minlength=n).astype(np.float64)) for _ in range(pb.N_BOOT)])
    lo, hi = np.percentile(bo, pb.CI); out[name] = dict(sample=sample, point=round(float(point), 6), fast=round(float(fast), 6), ci95=[round(float(lo), 6), round(float(hi), 6)], sd=round(float(bo.std(ddof=1)), 6))
    ref = os.path.join(pb.DET_DIR, "yolo12s.boot.npz")
    if sample == "first2000" and os.path.exists(ref):
        z = np.load(ref); d = bo - z["boots"]; out[name]["minus_yolo12s_conf025"] = dict(diff=round(float(point - z["point"]), 6), ci95=[round(float(v), 6) for v in np.percentile(d, pb.CI)], yolo12s=round(float(z["point"]), 6))
    print(name, out[name], flush=True)
json.dump(out, open(os.path.join(HERE, "..", "..", "stages_experiments", "revision", "bootstrap_channel_fix.json"), "w"), indent=1)
