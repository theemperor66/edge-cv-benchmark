#!/usr/bin/env python3
"""20 fixed COCO val2017 images, letterboxed to the input size of the models (640, 320, 512). Same images and order for every model. Usage: make_bench_images.py <coco val2017 dir> <out dir>"""
import cv2, glob, hashlib, json, numpy as np, os, random, sys
F = sorted(glob.glob(sys.argv[1] + "/*.jpg")); F = random.Random(20261222).sample(F, 20); info = {}
for s in (640, 320, 512):
    d = f"{sys.argv[2]}/bench_lb{s}"; os.makedirs(d, exist_ok=True)
    for i, f in enumerate(F):
        im = cv2.imread(f); h, w = im.shape[:2]; r = min(s / h, s / w); nw, nh = round(w * r), round(h * r); c = np.full((s, s, 3), 114, np.uint8); t, l = (s - nh) // 2, (s - nw) // 2
        c[t:t + nh, l:l + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR); p = f"{d}/{i:02d}_{os.path.basename(f)}"; cv2.imwrite(p, c, [cv2.IMWRITE_JPEG_QUALITY, 98]); info[os.path.relpath(p, sys.argv[2])] = hashlib.sha256(open(p, "rb").read()).hexdigest()
json.dump(info, open(f"{sys.argv[2]}/bench_lb_sha256.json", "w"), indent=1); print(len(info), "files")
