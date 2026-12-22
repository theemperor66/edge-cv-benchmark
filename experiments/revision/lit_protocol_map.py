#!/usr/bin/env python3
"""Literature-convention re-evaluation of the Stage-1 models (revision Tier 1, off-device, no hardware values).

Stage 1 reports mAP at the deployment operating point conf = 0.25 (MobileViTv2: 0.01). Published COCO values use a
very low confidence threshold. This script re-runs the SAME faithful detector replicas as paired_bootstrap_map.py
(first 2000 image ids of COCO val2017; the published Stage-1 table uses a random sample, seed 42, identical model-native preprocessing and NMS IoU) with only the
confidence threshold lowered to 0.001, and scores the detections with (a) the thesis evaluator and (b) pycocotools
(maxDets = 100). ViTDet-B and YOLO-NAS S cannot be run on the evaluation machine (framework failures) and are omitted.

Usage:  python3 lit_protocol_map.py infer <model>     (one process per model; detections -> results/revision_detections/<model>_c001.npz)
        python3 lit_protocol_map.py mnv3native          (check: torchvision preprocessing instead of letterbox)
        python3 lit_protocol_map.py analyze             (-> stages_experiments/revision/lit_protocol_map.json)
"""
import os, sys, json, time, datetime, io, contextlib, importlib.util as ilu
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
_spec = ilu.spec_from_file_location("pbm", os.path.join(HERE, "paired_bootstrap_map.py"))
pbm = ilu.module_from_spec(_spec); _spec.loader.exec_module(pbm)       # chdir(CODE), src.models stub, bm helpers
MODELS = ["yolov5n", "yolov5s", "yolov8n", "yolov8s", "yolo12n", "yolo12s", "rtdetr_l", "detr",
          "mobilenetv3_ssd", "mobilevitv2_ssd_0.5", "mobilevitv2_ssd_1.0"]
CONF = 0.001
OUT = os.path.join(pbm.THESIS, "stages_experiments", "revision", "lit_protocol_map.json")
LIT = {"yolov5n": 0.343, "yolov5s": 0.430, "yolov8n": 0.373, "yolov8s": 0.449, "yolo12n": 0.406, "yolo12s": 0.480,
       "rtdetr_l": 0.530, "detr": 0.420, "mobilenetv3_ssd": 0.213, "mobilevitv2_ssd_0.5": 0.212}   # tabLitCompare.tex

def infer(model):
    ds = pbm.load_subset(); det = pbm.bm.make_detector(model); det.load()
    det.confidence_threshold = CONF
    idx, cls, conf, box = [], [], [], []
    ev = pbm.bm.AccuracyEvaluator(score_threshold=CONF); t0 = time.time()
    for i, (sample, image) in enumerate(ds.iter_images(resize_to=None)):
        preds = det.predict(image)
        ev.add_predictions(image_id=sample.image_id, predictions=preds, ground_truths=sample.annotations)
        for p in preds:
            idx.append(i); cls.append(int(p.class_id)); conf.append(float(p.confidence)); box.append(tuple(map(float, p.bbox)))
        if (i + 1) % 250 == 0: pbm.log(f"{model}: {i+1}/{len(ds)} ({(time.time()-t0)/(i+1)*1000:.0f} ms/img)")
    pt = ev.compute_metrics()
    np.savez_compressed(os.path.join(pbm.DET_DIR, f"{model}_c001.npz"), img_idx=np.asarray(idx, np.int32),
                        cls=np.asarray(cls, np.int32), conf=np.asarray(conf, np.float64),
                        box=np.asarray(box, np.float64).reshape(-1, 4), image_ids=np.asarray([s.image_id for s in ds.samples]))
    meta = dict(model=model, conf=CONF, n_images=len(ds), n_pred=len(idx), own_map_50_95=round(pt.map_50_95, 6),
                own_map_50=round(pt.map_50, 6), secs=round(time.time() - t0, 1), timestamp=datetime.datetime.now().isoformat())
    json.dump(meta, open(os.path.join(pbm.DET_DIR, f"{model}_c001.meta.json"), "w"), indent=2)
    pbm.log("DONE", json.dumps(meta))

def infer_mnv3_native():
    """MobileNetV3-SSD with torchvision's own preprocessing (stretch to 320x320) instead of the prototype's letterbox; same weights, conf 0.001."""
    import cv2, torch
    ds = pbm.load_subset(); det = pbm.bm.make_detector("mobilenetv3_ssd"); det.load()
    idx, cls, conf, box = [], [], [], []
    for i, (sample, image) in enumerate(ds.iter_images(resize_to=None)):
        x = torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0
        with torch.no_grad(): o = det.model([x])[0]                      # model transform resizes to 320x320 and maps boxes back
        for b, sc, l in zip(o["boxes"].numpy(), o["scores"].numpy(), o["labels"].numpy()):
            if sc >= CONF and int(l) in det.coco91_to_80:
                idx.append(i); cls.append(det.coco91_to_80[int(l)]); conf.append(float(sc)); box.append(tuple(map(float, b)))
    np.savez_compressed(os.path.join(pbm.DET_DIR, "mobilenetv3_ssd_native_c001.npz"), img_idx=np.asarray(idx, np.int32), cls=np.asarray(cls, np.int32),
                        conf=np.asarray(conf, np.float64), box=np.asarray(box, np.float64).reshape(-1, 4), image_ids=np.asarray([s_.image_id for s_ in ds.samples]))
    pbm.log("DONE native", pycoco("mobilenetv3_ssd_native"))

def pycoco(model):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    ann = os.path.join(pbm.CODE, "datasets/coco_val/annotations/instances_val2017.json")
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(ann)
    cats = [c["id"] for c in json.load(open(ann))["categories"]]
    z = np.load(os.path.join(pbm.DET_DIR, f"{model}_c001.npz")); ids = [int(x) for x in z["image_ids"]]
    b = z["box"]; xywh = np.c_[b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]]
    dets = [{"image_id": ids[i], "category_id": cats[c], "bbox": [float(v) for v in bb], "score": float(s)}
            for i, c, bb, s in zip(z["img_idx"], z["cls"], xywh, z["conf"])]
    with contextlib.redirect_stdout(io.StringIO()):
        E = COCOeval(gt, gt.loadRes(dets), "bbox"); E.params.imgIds = ids
        E.evaluate(); E.accumulate(); E.summarize()
    return round(float(E.stats[0]), 4)

def analyze():
    from scipy.stats import spearmanr
    import pandas as pd
    s1 = json.load(open(os.path.join(pbm.S1, "accuracy_results_val.json")))
    base = pd.read_csv(os.path.join(pbm.S1, "baseline_fp32_results.csv")).set_index("model")
    res = {"conf": CONF, "subset": "first 2000 images of COCO val2017", "models": {}}
    for m in MODELS:
        p = os.path.join(pbm.DET_DIR, f"{m}_c001.meta.json")
        if not os.path.exists(p): continue
        meta = json.load(open(p))
        ref = json.load(open(os.path.join(pbm.S1, f"bootmap_{m}.json")))["point_map_50_95"]     # Stage-1 threshold, SAME first-2000 subset
        res["models"][m] = dict(stage1_table_random42=round(s1[m]["map_50_95"], 4), stage1_conf_first2000=round(ref, 4), own_c001=round(meta["own_map_50_95"], 4),
                                pycoco_c001=pycoco(m), literature=LIT.get(m), n_pred=meta["n_pred"])
        r = res["models"][m]; r["threshold_effect"] = round(r["own_c001"] - r["stage1_conf_first2000"], 4)
        r["pycoco_minus_lit"] = None if r["literature"] is None else round(r["pycoco_c001"] - r["literature"], 4)
    if os.path.exists(os.path.join(pbm.DET_DIR, "mobilenetv3_ssd_native_c001.npz")):
        v = pycoco("mobilenetv3_ssd_native"); res["mobilenetv3_ssd_native_preprocessing"] = dict(pycoco_c001=v, literature=0.213, pycoco_minus_lit=round(v - 0.213, 4))
    ms = list(res["models"])
    lat = [float(base.loc[m, "mean_latency_ms"]) for m in ms]
    res["spearman_map_latency"] = {"stage1": round(float(spearmanr([res["models"][m]["stage1_table_random42"] for m in ms], lat).statistic), 4),
                                   "own_c001": round(float(spearmanr([res["models"][m]["own_c001"] for m in ms], lat).statistic), 4),
                                   "pycoco_c001": round(float(spearmanr([res["models"][m]["pycoco_c001"] for m in ms], lat).statistic), 4),
                                   "n_models": len(ms)}
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps(res, indent=1))

if __name__ == "__main__":
    {"infer": lambda: infer(sys.argv[2]), "mnv3native": infer_mnv3_native, "analyze": analyze}[sys.argv[1]]()
