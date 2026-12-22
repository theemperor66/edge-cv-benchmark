#!/usr/bin/env python3
"""Accuracy ON the Raspberry Pi 5: runs INT8 files with the same decoding as eval_new_exports.py over the first 2000 val2017 images and stores the detections (npz, evaluated off-device with the same evaluator).
Usage on the Pi, in ~/bsc-cv: python pi_accuracy.py ids.json image_dir out_dir name=path.tflite [...]"""
import json, os, sys, time, types, importlib.util as ilu, importlib.metadata as md
import numpy as np, cv2
from ai_edge_litert.interpreter import Interpreter
tf = types.ModuleType("tensorflow"); tf.lite = types.SimpleNamespace(Interpreter=lambda model_path, num_threads=4, experimental_delegates=None: Interpreter(model_path=model_path, num_threads=num_threads)); sys.modules["tensorflow"] = tf
s = ilu.spec_from_file_location("b", "scripts/benchmark_tflite_int8_accuracy.py"); b = ilu.module_from_spec(s); s.loader.exec_module(b); inv = {int(c): i for i, c in enumerate(b.COCO80_TO_91)}
ids = json.load(open(sys.argv[1])); os.makedirs(sys.argv[3], exist_ok=True)
for a in sys.argv[4:]:
    name, path = a.split("="); out = f"{sys.argv[3]}/{name}.npz"
    if os.path.exists(out): continue
    d = b.TFLiteDetector(path, conf_threshold=0.001, iou_threshold=0.6); I, C, S, B = [], [], [], []; t = time.time()
    for k, (i, f) in enumerate(ids):
        im = cv2.imread(f"{sys.argv[2]}/{f}"); assert im is not None, f
        for p in d.predict(im):
            x, y, w, h = p["bbox"]; I.append(k); C.append(inv.get(int(p["category_id"]), int(p["category_id"]) - 1)); S.append(float(p["score"])); B.append((x, y, x + w, y + h))
        if (k + 1) % 250 == 0: print(time.strftime("%H:%M:%S"), name, k + 1, f"{time.time() - t:.0f} s", flush=True)
    np.savez_compressed(out, img_idx=np.asarray(I, np.int32), cls=np.asarray(C, np.int32), conf=np.asarray(S, np.float64), box=np.asarray(B, np.float64).reshape(-1, 4), image_ids=np.asarray([str(i) for i, _ in ids]), litert=md.version("ai-edge-litert"))
    print("DONE", name, len(I), flush=True)
print("ALL_DONE", flush=True)
