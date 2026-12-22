#!/usr/bin/env python3
"""
MobileViTv2-SSD accuracy recalibration.

Accuracy/Precision/Recall are hardware-independent (deterministic given model,
images, preprocessing, thresholds) -> valid to run on the Mac. Power/latency in
the thesis stay the (correct) Pi measurements; only accuracy is recomputed.

Method (faithful + efficient):
  * SAME fixed 2000-image subset as Stufe 1 (COCODataset.load(max_images=2000),
    first 2000 image-ids from instances_val2017.json -- identical selection).
  * SAME evaluator (src.evaluation.accuracy.AccuracyEvaluator) and SAME detector
    (edgebench.models.mobilevitv2_ssd) as the baseline.
  * Run inference ONCE per model at conf=0.001 (NMS=0.5), store all detections,
    then re-evaluate at a sweep of operating-point thresholds. mAP@[.5:.95] is
    ranking-based (threshold-independent); precision/recall are at the operating
    point -> shows the 0.024-precision is purely a conf-threshold artefact and
    yields a recalibrated operating point.

Self-check: the conf=0.01 row must reproduce the thesis baseline
  (MobileViTv2-0.5: mAP~0.214, prec~0.024 ; -1.0: mAP~0.265, prec~0.029).
If it does not, the pipeline is not faithfully reproduced -> do NOT use results.
"""
import os, sys, json, csv, time, datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

# Force the pure-python protobuf backend: importing the MobileViTv2-SSD detector
# pulls edgebench.models.__init__ -> model_factory -> litert, and on macOS ARM64
# TensorFlow's protobuf C++ static initializer can otherwise hang before main().
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

from edgebench.evaluation.dataset import COCODataset
from edgebench.evaluation.accuracy import AccuracyEvaluator
from edgebench.models.mobilevitv2_ssd import MobileViTv2SSDDetector

SUBSET = 2000
CONF_SWEEP = [0.01, 0.05, 0.10, 0.20, 0.25, 0.30, 0.40, 0.50]
THESIS_BASELINE = {0.5: dict(map_50_95=0.214, precision=0.024),
                   1.0: dict(map_50_95=0.265, precision=0.029)}
OUT_DIR = os.path.join(ROOT, "results")
THESIS_REPO = "results/stage1"

def log(*a): print(*a, flush=True)

def main():
    t0 = time.time()
    log(f"[{datetime.datetime.now():%H:%M:%S}] loading COCO subset (first {SUBSET} of val2017)...")
    ds = COCODataset(root_path="datasets/coco_val")
    ds.load(max_images=SUBSET)
    log(f"  {len(ds)} images, {len(ds.class_names)} classes")

    results = {}
    sweep_rows = []
    for wm in (0.5, 1.0):
        log(f"\n=== MobileViTv2-SSD {wm} : single inference pass @conf=0.001, NMS=0.5 ===")
        det = MobileViTv2SSDDetector(width_multiplier=wm,
                                     confidence_threshold=0.001,
                                     nms_threshold=0.5)
        det.load()
        stored = []  # (image_id, [Detection], [GroundTruthBox])
        n = 0
        ts = time.time()
        for sample, image in ds.iter_images(resize_to=None):
            preds = det.predict(image)
            stored.append((sample.image_id, preds, sample.annotations))
            n += 1
            if n % 250 == 0:
                log(f"  {n}/{len(ds)}  ({(time.time()-ts)/n*1000:.0f} ms/img)")
        log(f"  inference done: {n} imgs in {time.time()-ts:.0f}s")

        per_conf = {}
        for conf in CONF_SWEEP:
            ev = AccuracyEvaluator(score_threshold=conf)
            for img_id, preds, gts in stored:
                ev.add_predictions(image_id=img_id, predictions=preds, ground_truths=gts)
            r = ev.compute_metrics()
            row = dict(map_50_95=round(r.map_50_95, 4), map_50=round(r.map_50, 4),
                       precision=round(r.precision, 4), recall=round(r.recall, 4),
                       true_positives=r.true_positives, false_positives=r.false_positives,
                       false_negatives=r.false_negatives, num_predictions=r.num_predictions)
            per_conf[f"{conf:.2f}"] = row
            sweep_rows.append(dict(model=f"mobilevitv2_ssd_{wm}", conf_threshold=conf, **row))
            log(f"  conf={conf:.2f}  mAP[.5:.95]={row['map_50_95']:.3f}  mAP@.5={row['map_50']:.3f}"
                f"  P={row['precision']:.3f}  R={row['recall']:.3f}  FP={row['false_positives']}")

        # fidelity self-check at conf=0.01 vs known thesis baseline
        b = per_conf["0.01"]; exp = THESIS_BASELINE[wm]
        ok = (abs(b["map_50_95"] - exp["map_50_95"]) < 0.03 and
              abs(b["precision"] - exp["precision"]) < 0.02)
        log(f"  >> fidelity check @conf0.01: got mAP={b['map_50_95']:.3f}/P={b['precision']:.3f}"
            f"  expected ~{exp['map_50_95']}/{exp['precision']}  -> {'OK' if ok else 'MISMATCH (do not use!)'}")
        results[f"mobilevitv2_ssd_{wm}"] = dict(
            resolution="320x320", nms_threshold=0.5, subset_images=len(ds),
            fidelity_ok=bool(ok), thesis_baseline=exp, by_conf=per_conf,
            timestamp=datetime.datetime.now().isoformat())

    os.makedirs(OUT_DIR, exist_ok=True)
    jpath = os.path.join(OUT_DIR, "mobilevitv2_recal.json")
    cpath = os.path.join(OUT_DIR, "mobilevitv2_conf_sweep.csv")
    json.dump(results, open(jpath, "w"), indent=2)
    with open(cpath, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys())); w.writeheader()
        w.writerows(sweep_rows)
    # mirror into the thesis artifact folder
    try:
        import shutil
        shutil.copy(jpath, os.path.join(THESIS_REPO, "mobilevitv2_recal.json"))
        shutil.copy(cpath, os.path.join(THESIS_REPO, "mobilevitv2_conf_sweep.csv"))
        log(f"\ncopied artifacts into thesis repo: {THESIS_REPO}")
    except Exception as e:
        log(f"\n(could not copy into thesis repo: {e})")
    log(f"\nDONE in {time.time()-t0:.0f}s -> {jpath}\n{cpath}")

if __name__ == "__main__":
    main()
