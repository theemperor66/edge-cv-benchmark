#!/usr/bin/env python3
"""Cross-check of the own COCO-style evaluator against pycocotools on the saved per-image detections
(revision Tier 1; deterministic, off-device). Inputs: per-image detections written by paired_bootstrap_map.py infer
(BSC_CV_ROOT/results/revision_detections/*.npz + .meta.json) and the COCO val2017 annotations.
Output: stages_experiments/revision/pycocotools_crosscheck.json. Usage: python3 pycocotools_crosscheck.py <arm> [<arm> ...]
"""
import json, numpy as np, sys, os, io, contextlib
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
CODE=os.path.expanduser(os.environ.get("BSC_CV_ROOT", "~/code/bsc-cv"))
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
THESIS = os.environ.get("THESIS_ROOT", os.path.join(REPO, "results", "reference"))
ANN=os.path.join(CODE, "datasets/coco_val/annotations/instances_val2017.json")
DD=os.path.join(CODE, "results/revision_detections")
with contextlib.redirect_stdout(io.StringIO()):
    gt=COCO(ANN)
cats=[c["id"] for c in json.load(open(ANN))["categories"]]
arms=sys.argv[1:]
out={}
for arm in arms:
    z=np.load(os.path.join(DD,arm+".npz"))
    ids=[int(x) for x in z["image_ids"]]
    b=z["box"]; xywh=np.c_[b[:,0],b[:,1],b[:,2]-b[:,0],b[:,3]-b[:,1]]
    dets=[{"image_id":ids[i],"category_id":cats[c],"bbox":[float(v) for v in bb],"score":float(s)} for i,c,bb,s in zip(z["img_idx"],z["cls"],xywh,z["conf"])]
    meta=json.load(open(os.path.join(DD,arm+".meta.json")))
    res={}
    for md in (100, 10**6):
        with contextlib.redirect_stdout(io.StringIO()):
            dt=gt.loadRes(dets) if dets else None
            E=COCOeval(gt,dt,"bbox"); E.params.imgIds=ids; E.params.maxDets=[1,10,md]
            E.evaluate(); E.accumulate(); E.summarize()
        res["maxDets%d"%md]=round(float(E.stats[0]),4)
    out[arm]=dict(own=meta["point_map_50_95"], pycoco_100=res["maxDets100"], pycoco_nocap=res["maxDets1000000"], n_pred=meta["n_pred"])
    print(arm, out[arm], flush=True)
json.dump(out,open(os.path.join(THESIS, "stages_experiments/revision/pycocotools_crosscheck.json"),"w"),indent=1)
