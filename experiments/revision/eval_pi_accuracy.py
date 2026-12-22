#!/usr/bin/env python3
"""mAP of INT8 files executed ON the Pi (pi_accuracy.py, LiteRT 2.1.0) with the evaluator and the 2000 images of eval_new_exports.py, compared with the off-device run of the same files (mAP and detections). Writes stages_experiments/revision/pi_accuracy.json
Usage: eval_pi_accuracy.py <directory with the npz files from the Pi>"""
import sys; sys.modules["tensorflow"] = None
import os, json, glob
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); D = sys.argv[1]; sys.argv = ["x"]
import paired_bootstrap_map as pb, numpy as np
OUT = os.path.join(HERE, "..", "..", "results", "reference", "stages_experiments", "revision", "pi_accuracy.json"); out = json.load(open(OUT)) if os.path.exists(OUT) else {}; ds = pb.load_subset()
for f in sorted(glob.glob(D + "/*.npz")):
    n = os.path.basename(f)[:-4]; arm = "pi_" + n
    if "n_identical" in out.get(n, {}): continue
    z = dict(np.load(f)); assert [str(s.image_id) for s in ds.samples] == list(map(str, z["image_ids"])); z["image_ids"] = np.asarray([s.image_id for s in ds.samples]); np.savez_compressed(os.path.join(pb.DET_DIR, arm + ".npz"), **z); pb.ARMS[arm] = (n + " on the Pi", None, None)
    mac = n.replace("_", "_v2_", 1); r = np.load(os.path.join(pb.DET_DIR, mac + ".npz")); p = pb._prep(arm, ds)[3]; key = lambda q: {(int(i), int(c), round(float(s), 4), *(round(float(v)) for v in b)) for i, c, s, b in zip(q["img_idx"], q["cls"], q["conf"], q["box"])}; a, b = key(z), key(r)
    out[n] = dict(litert=str(z["litert"]), map_pi=round(float(p), 6), map_off_device=round(float(np.load(os.path.join(pb.DET_DIR, mac + ".boot.npz"))["point"]), 6), n_pi=len(z["conf"]), n_off_device=len(r["conf"]), n_identical=len(a & b)); print(n, out[n], flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
