#!/usr/bin/env python3
"""YOLO26 n/s 'true COCO' mAP at conf=0.001 on the fixed 2000-image subset
(matches the thesis lit-compare methodology). Mac-only (torch, no TF).
Run: ./venv_yolo26/bin/python scripts/yolo26_conf001.py
Out: results/yolo26_conf001.json"""
import os, sys, json, time, datetime
ROOT = "."; sys.path.insert(0, ROOT); os.chdir(ROOT)
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
try:
    import certifi; os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except Exception: pass
from edgebench.evaluation.dataset import COCODataset
from edgebench.evaluation.accuracy import AccuracyEvaluator
from edgebench.models.yolo import YOLODetector

def log(*a): print(f"[{datetime.datetime.now():%H:%M:%S}]", *a, flush=True)

ds = COCODataset(root_path="datasets/coco_val"); ds.load(max_images=2000)
log(f"subset {len(ds)} images")
out = {}
for name in ["yolo26n", "yolo26s"]:
    log(f"=== {name} @ conf=0.001 ===")
    det = YOLODetector(model_name=name, variant="fp32", confidence_threshold=0.001, iou_threshold=0.6)
    det.load()
    ev = AccuracyEvaluator(score_threshold=0.001); t0 = time.time()
    for i, (sample, image) in enumerate(ds.iter_images(resize_to=None), 1):
        ev.add_predictions(sample.image_id, det.predict(image), sample.annotations)
        if i % 500 == 0: log(f"  {i}/{len(ds)}")
    r = ev.compute_metrics()
    out[name] = dict(map_50_95=round(r.map_50_95, 4), map_50=round(r.map_50, 4),
                     precision=round(r.precision, 4), recall=round(r.recall, 4),
                     conf=0.001, num_images=r.num_images, secs=round(time.time()-t0, 0))
    log(f"  mAP@[.5:.95]={out[name]['map_50_95']}  mAP@.5={out[name]['map_50']}  P={out[name]['precision']} R={out[name]['recall']}")
    json.dump(out, open("results/yolo26_conf001.json", "w"), indent=2)
log("DONE -> results/yolo26_conf001.json")
