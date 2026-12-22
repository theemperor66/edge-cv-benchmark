#!/usr/bin/env python3
"""Generates scripts/colab/quantization_pipeline.ipynb (avoids hand-escaping JSON).
Run: python3 scripts/colab/_build_quant_notebook.py"""
import json, os

cells = []
def md(s):   cells.append({"cell_type":"markdown","metadata":{},"source":s})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s})

md("""# YOLO INT8 quantization pipeline — PTQ + QAT (Colab **GPU** runtime)
Builds the deployable INT8 `.tflite` models for **YOLOv8s** and **YOLO26** for the thesis F2 comparison (PTQ vs QAT).
Grounded in current (2026) tooling research — the non-obvious bits are commented.

**Use a GPU runtime** (Runtime → Change runtime type → GPU). The GPU does QAT fine-tuning; the **export step is run CPU-forced in a subprocess** (`CUDA_VISIBLE_DEVICES=-1`) because `onnx2tf` graph conversion isn't GPU-bound and the GPU-TF build is the prime suspect for the hang.

Then: bring the `.tflite` to the **Mac** for the 2000-image mAP (existing harness) and to the **Pi** for latency/energy.

Key facts baked in:
- **Don't hand-pin TF/onnx2tf** — install `ultralytics==8.4.74` and let it auto-install its *tested* export set on first export.
- **YOLO26 is end2end (NMS-free) by default** → output `(1,300,6)`. We export `end2end=False` to get the `[1,84,8400]` head that matches the eval code and sidesteps the end2end-decode int8 bug (Ultralytics #23557).
- **Ultralytics ≥8.3.202 splits boxes/scores** into separate INT8 output tensors (independent scales) → avoids the single-scale score collapse we saw on the old files.
- **MCT-GPTQ cannot emit TFLite from PyTorch** (ONNX/IMX only) — so the "second method" is **QAT**, done as a quant-aware fine-tune that re-seeds the same Ultralytics export (Route B). The native litert-torch QAT export is broken (issues #355/#364).""")

code("""# CELL 1 — install (GPU runtime). Do NOT hand-pin TF; let Ultralytics manage export deps on first export.
import sys, subprocess, time
print('Python', sys.version.split()[0])
import torch
print('CUDA', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '(no GPU!)')
print('installing ultralytics 8.4.74 + ai-edge-litert (+ torchao for QAT)...', flush=True)
subprocess.run([sys.executable,'-m','pip','install','-q','ultralytics==8.4.74','ai-edge-litert','torchao'], check=False)
import ultralytics; print('ultralytics', ultralytics.__version__)""")

code(r'''# CELL 1b — FAIR calibration set: N_CALIB COCO **train2017** images, seed 42.
# CRITICAL — calibration MUST come from the TRAIN split, NEVER val2017. val2017 is the EVALUATION
# split (the thesis 2000-image mAP subset lives there); calibrating on it = data leakage / a
# threat to validity. The original thesis already calibrated on train data
# (coco128 = 128 train2017 images); we use the SAME split with more images, so this is a strict
# fairness upgrade, not a method change. Same calib for ALL arms (PTQ + QAT, all models).
import os, json, random, shutil, subprocess, yaml, urllib.request, concurrent.futures as cf
from ultralytics import YOLO
N_CALIB = 300                                   # >=300 (>2x coco128). onnx2tf calibrates EACH int8
# variant separately on CPU (~N_CALIB imgs x3 passes), so keep it tight: 300 ~= 9 min/pass, accuracy
# saturates well before this. We fetch the N images INDIVIDUALLY to avoid the ~18GB train2017.zip.
if not os.path.exists('/content/coco_ann/annotations/instances_train2017.json'):
    os.makedirs('/content/coco_ann', exist_ok=True)
    print('downloading COCO train annotations (~241MB, just for the train filename list)...', flush=True)
    subprocess.run('wget -q http://images.cocodataset.org/annotations/annotations_trainval2017.zip -O /content/a.zip '
                   '&& unzip -q -o /content/a.zip -d /content/coco_ann', shell=True, check=True)
train_files = [im['file_name'] for im in
               json.load(open('/content/coco_ann/annotations/instances_train2017.json'))['images']]
random.seed(42); calib = random.sample(train_files, N_CALIB)          # deterministic train sample
shutil.rmtree('/content/calib', ignore_errors=True); os.makedirs('/content/calib/images')
def _fetch(f):                                                        # pull one train2017 image from the public bucket
    try:
        urllib.request.urlretrieve(f'http://images.cocodataset.org/train2017/{f}', f'/content/calib/images/{f}')
        return 1
    except Exception:
        return 0
with cf.ThreadPoolExecutor(max_workers=16) as ex:
    ok = sum(ex.map(_fetch, calib))
yaml.safe_dump({'path':'/content/calib','train':'images','val':'images','names':YOLO('yolov8s.pt').names}, open('/content/calib.yaml','w'))  # Ultralytics requires train key; INT8 calib reads val=images
print(f'calibration set ready: {ok}/{N_CALIB} TRAIN2017 images (ZERO overlap with the val2017 eval split) -> /content/calib.yaml')''')

code(r'''# CELL 2 — PTQ INT8 export, CPU-FORCED subprocess (the keystone: does hiding the GPU fix the onnx2tf hang?)
# Heartbeat every 15s + hard timeout so it can never hang silently like before.
import os, subprocess, sys, time, threading, glob
from pathlib import Path

EXPORT_WORKER = r"""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'          # MUST precede TF import -> no CUDA init -> no hang
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
try: tf.config.set_visible_devices([], 'GPU')
except Exception: pass
assert not tf.config.list_logical_devices('GPU'), 'GPU still visible to TF!'
from ultralytics import YOLO
weights, data_yaml, end2end = sys.argv[1], sys.argv[2], sys.argv[3] == '1'
print('START', weights, 'end2end', end2end, flush=True)
kw = dict(format='tflite', int8=True, data=data_yaml, imgsz=640, batch=1, nms=False)
if 'yolo26' in os.path.basename(weights).lower(): kw['end2end'] = end2end   # one-line: no indented block to auto-mangle
print('EXPORTED', YOLO(weights).export(**kw), flush=True)
"""
open('export_worker.py','w').write(EXPORT_WORKER)

def export(weights, end2end='0', data='/content/calib.yaml', timeout=3600):   # 3 calibrated variants x ~9 min @300 imgs
    stem = Path(weights).stem; log = f'/content/{stem}_export.log'
    print(f"\n=== EXPORT {weights} (end2end={end2end}, CPU-forced, timeout {timeout}s) ===", flush=True)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '-1'}
    t0 = time.time()
    with open(log,'w') as lf:
        p = subprocess.Popen([sys.executable,'-u','export_worker.py',weights,data,end2end],
                             stdout=lf, stderr=subprocess.STDOUT, env=env)
    done = threading.Event()
    def hb():
        while not done.is_set():
            try: tail = open(log).read().splitlines()[-1][:80]
            except Exception: tail = ''
            print(f'  [t+{time.time()-t0:5.0f}s] {tail}', flush=True); done.wait(15)
    threading.Thread(target=hb, daemon=True).start()
    timer = threading.Timer(timeout, p.kill); timer.start()
    p.wait(); timer.cancel(); done.set(); el = time.time()-t0
    print('  ' + '\n  '.join(open(log).read().splitlines()[-3:]))
    killed = el >= timeout
    print(f'  -> rc={p.returncode} in {el:.0f}s' + (' (TIMEOUT-KILLED -> hang NOT fixed by CPU-forcing)' if killed else ''))
    return (p.returncode == 0) and not killed

results = {}
results['yolov8s'] = export('yolov8s.pt', '0')           # control: if THIS works, CPU-forcing fixed the hang
results['yolo26s'] = export('yolo26s.pt', '0')           # end2end=False -> [1,84,8400], matches eval, avoids #23557
results['yolo26n'] = export('yolo26n.pt', '0')
print('\nPTQ EXPORT SUMMARY:', results)''')

code(r'''# CELL 2b — what actually landed on disk. onnx2tf writes each variant AS IT FINISHES, so even a
# TIMEOUT-KILLED run usually leaves the earlier variants (integer_quant, full_integer_quant) on disk.
# Run this regardless of rc to see if we already have a usable INT8 file.
import glob, os
for stem in ['yolov8s','yolo26s','yolo26n']:
    d = f'{stem}_saved_model'
    fs = sorted(glob.glob(f'{d}/*.tflite')) if os.path.isdir(d) else []
    print(stem, '->', [(os.path.basename(f), f'{os.path.getsize(f)/1e6:.1f}MB') for f in fs] or '(none)')''')

code(r'''# CELL 3 — VALIDATE numerically (guilty until proven): scores must survive on real images.
import numpy as np, cv2, glob, os
from ai_edge_litert.interpreter import Interpreter
imgs = sorted(glob.glob('/content/calib/images/*.jpg'))[:8]   # reuse the calibration images for the score check
# onnx2tf names the INT8 flavor differently across versions; check every plausible name.
INT8_PATS = ('*_full_integer_quant.tflite','*_integer_quant.tflite','*_int8.tflite')
def find_int8(stem):                                           # all int8-family files, dedup, full_integer first
    out = []
    for pat in INT8_PATS: out += sorted(glob.glob(f'{stem}_saved_model/{pat}'))
    return list(dict.fromkeys(out))
def sanity(path):
    it = Interpreter(model_path=path); it.allocate_tensors()
    inp = it.get_input_details()[0]; outs = it.get_output_details()
    isc, izp = inp['quantization']; mx = 0.0
    for ip in imgs:
        im = cv2.cvtColor(cv2.resize(cv2.imread(ip),(640,640)), cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
        x = im[None]
        if inp['dtype'] != np.float32: x = np.clip(np.round(x/isc+izp),-128,127).astype(inp['dtype'])
        it.set_tensor(inp['index'], x); it.invoke()
        for o in outs:
            a = it.get_tensor(o['index']).astype(np.float32)
            if o['dtype'] != np.float32:
                osc, ozp = o['quantization']; a = (a-ozp)*osc
            if a.ndim == 3 and 84 in a.shape:          # combined [1,84,8400]
                ax = 1 if a.shape[1]==84 else 2
                sc = a[0,4:] if ax==1 else a[0,:,4:]; mx = max(mx, float(sc.max()))
            elif a.size and a.max() <= 1.5:            # a split score tensor
                mx = max(mx, float(a.max()))
    print(f'  {path.split("/")[-1]:42} outs={[list(o["shape"]) for o in outs]} max_score~{mx:.3f} -> {"OK" if mx>0.1 else "CHECK: scores low/0"}')
for stem in ['yolov8s','yolo26s','yolo26n']:
    cands = find_int8(stem)
    print(stem, '->', [os.path.basename(c) for c in cands] or '(none yet)')
    for p in cands: sanity(p)''')

md("""## QAT — the second optimization technique (experimental arm)
**Strategy (Route B):** a short **quant-aware fine-tune** that nudges the float weights toward INT8-friendliness, then **re-exports those fine-tuned weights through the same CPU-forced Ultralytics path** (Cell 2). The QAT is a better-conditioned *seed*; the actual INT8 still comes from Cell 2's onnx2tf export, so all thesis arms share one export backend.

**Core-torch fake-quant (no torchao / no PT2E).** On this Colab (torch 2.11 + torchao 0.10) the PT2E/`XNNPACKQuantizer` API is **absent** (verified by a package scan), and a newer torchao would jeopardize the working PTQ env. So Cell 4 uses *only* core ops: per-channel symmetric fake-quant (`torch.fake_quantize_per_channel_affine`, axis 0, ±127, zp 0) attached to every `Conv2d.weight` via `torch.nn.utils.parametrize`. The functional op carries a true straight-through estimator, so KD gradients (MSE vs a frozen FP32 teacher on the 300-image calib set) flow to the raw FP32 weights. At the end every parametrization is stripped (`remove_parametrizations(leave_parametrized=False)`) → `yolov8s_qat.pt` is a **vanilla FP32 Ultralytics checkpoint** Cell 2's export loads like any other.

*Design note:* this cell was hardened by an adversarial design pass. The decisive fix — a freshly loaded `YOLO().model` has **all params frozen**, so without `student.requires_grad_(True)` the optimizer is empty and the "QAT" silently trains nothing. The FP32 save is manual because `YOLO.save()` force-casts to FP16.

> Experimental arm — expect to iterate. Cells 1–3 (PTQ) remain the immediate, high-confidence deliverable.""")

# CELL 4 — core-torch fake-quant QAT seed (Route B). Sourced from _cell4_qat.py
# (kept as a standalone file so its 150 lines stay py_compile-checkable and avoid raw-string escaping).
code(open(os.path.join(os.path.dirname(__file__), "_cell4_qat.py")).read())

code(r'''# CELL 5 — export the QAT-finetuned weights via the SAME CPU-forced Ultralytics path (Route B)
ok_qat = export('yolov8s_qat.pt', '0')          # reuses export() from Cell 2
print('QAT export ok:', ok_qat)
# (then validate with Cell 3's sanity() on yolov8s_qat_saved_model/*_int8.tflite)''')

code(r'''# CELL 6b — BENCHMARK (size + LiteRT latency). Mirrors the Pi protocol in scripts/benchmark_yolo_int8_pi.py
#   (num_threads=4, warmup, per-inference perf_counter, compute_latency_stats fields).
# *** Colab CPU is NOT the deployment target -> latency here is a DRY-RUN / harness smoke-test ONLY. ***
# Thesis latency+energy come from running benchmark_yolo_int8_pi.py ON THE PI 5 (fixed governor, TC66C meter).
# What IS valid & portable from this cell: model FILE SIZE (memory footprint) + the INT8-vs-FP32 *direction*.
import os, glob, time, json, numpy as np, cv2
from ai_edge_litert.interpreter import Interpreter
N_WARMUP, N_REPS, THREADS = 10, 50, 4          # THREADS=4 == Pi 5 cores == edgebench/models/litert.py default
_img = sorted(glob.glob('/content/calib/images/*.jpg'))[0]

def bench(path):
    it = Interpreter(model_path=path, num_threads=THREADS); it.allocate_tensors()
    inp = it.get_input_details()[0]
    im = cv2.cvtColor(cv2.resize(cv2.imread(_img),(640,640)),cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
    x = im[None]; isc,izp = inp['quantization']
    if inp['dtype'] != np.float32: x = np.clip(np.round(x/isc+izp),-128,127).astype(inp['dtype'])
    for _ in range(N_WARMUP): it.set_tensor(inp['index'], x); it.invoke()
    ms = []
    for _ in range(N_REPS):
        t0 = time.perf_counter(); it.set_tensor(inp['index'], x); it.invoke(); ms.append((time.perf_counter()-t0)*1e3)
    a = np.array(ms)
    return dict(size_mb=os.path.getsize(path)/1e6, median=float(np.median(a)), mean=float(a.mean()),
                p95=float(np.percentile(a,95)), p99=float(np.percentile(a,99)), std=float(a.std()),
                fps=1000.0/float(a.mean()) if a.mean() else 0.0)

INT8_PATS = ('*_full_integer_quant.tflite','*_integer_quant.tflite','*_int8.tflite')   # full_ first so dedup keeps it
print(f'{"variant":50} {"size_MB":>7} {"med_ms":>7} {"p95_ms":>7} {"FPS":>6} {"vs_fp32":>7}   [Colab CPU DRY-RUN]')
rows = {}
for stem in ['yolov8s','yolo26s','yolo26n','yolov8s_qat']:
    d = f'{stem}_saved_model'
    if not os.path.isdir(d): continue
    fp = sorted(glob.glob(f'{d}/*_float32.tflite')); base = None
    if fp:
        b = bench(fp[0]); base = b['median']; rows[os.path.basename(fp[0])] = b
        print(f'{os.path.basename(fp[0]):50} {b["size_mb"]:7.1f} {b["median"]:7.1f} {b["p95"]:7.1f} {b["fps"]:6.1f} {"1.00x":>7}')
    seen = set()
    for pat in INT8_PATS:
        for f in sorted(glob.glob(f'{d}/{pat}')):
            if f in seen: continue
            seen.add(f); r = bench(f); rows[os.path.basename(f)] = r
            sp = f'{base/r["median"]:.2f}x' if base else '-'
            print(f'{os.path.basename(f):50} {r["size_mb"]:7.1f} {r["median"]:7.1f} {r["p95"]:7.1f} {r["fps"]:6.1f} {sp:>7}')
json.dump(rows, open('/content/benchmark_colab_dryrun.json','w'), indent=2)
print('\nSIZE = real/portable thesis metric. LATENCY/FPS = dry-run only; real numbers from the Pi harness.')''')

code(r'''# CELL 7 — bundle every produced INT8 tflite for download.
# -> control host for mAP: unzip, then python experiments/stage2_quantization/benchmark_tflite_int8_accuracy.py --tflite-dir <dir>
# -> Pi for latency/energy. We keep ALL int8 flavors (integer_quant + full_integer_quant + int8) so the
#    Mac eval can compare them and we pick the best per model. (*_integer_quant matches the full_ variant too.)
import shutil, glob, os
os.makedirs('quant_out', exist_ok=True)
seen = set()
for f in glob.glob('*_saved_model/*_integer_quant.tflite') + glob.glob('*_saved_model/*_int8.tflite'):
    if f in seen: continue
    seen.add(f)
    dst = 'quant_out/' + os.path.basename(os.path.dirname(f)).replace('_saved_model','') + '__' + os.path.basename(f)
    shutil.copy2(f, dst); print('bundled', dst)
shutil.make_archive('quant_models','zip','quant_out')
print(f'zip ready: quant_models.zip ({len(seen)} tflite)')
try:
    from google.colab import files; files.download('quant_models.zip')
except Exception as e:
    print('download manually from the Files panel:', e)''')

md("""## Notes / known limits (for the thesis methodology)
- **GPTQ (Sony MCT) → TFLite is not viable from PyTorch** (MCT-PyTorch emits only ONNX/TorchScript/IMX500; TFLite is Keras-only). This is itself a documentable result: *gradient-PTQ tooling targets ONNX/NPU, not the LiteRT CPU path*. If a GPTQ arm is wanted, the only route is MCT-GPTQ→ONNX→onnx2tf→TFLite, where TFLiteConverter re-quantizes (diluting the GPTQ provenance) — report that caveat.
- **QAT is the practical second method**, framed as *quant-aware fine-tune re-seeding the Ultralytics INT8 export* (Route B), since native QAT→TFLite (litert-torch) is broken for YOLO (#355/#364).
- If Cell 2 (PTQ) still hangs even CPU-forced, the GPU-TF hypothesis is wrong and we pivot (different Linux box / onnx2tf version) — the timeout makes that fail fast instead of silently.
- **Calibration cost is multiplied by variant count:** Ultralytics' INT8 export makes onnx2tf emit `integer_quant` + `full_integer_quant` + `int8`, **each separately calibrated** over the rep-dataset on CPU (~9 min/pass @300 imgs). Hence `N_CALIB=300` (>2x coco128, fairness preserved) rather than 500 — keeps each model ~30 min and the full PTQ+QAT sweep within one Colab session. The CPU-forced subprocess is confirmed to convert correctly (no hang); the only cost is wall-clock, bounded by the 3600 s timeout.""")

nb = {"cells": cells, "metadata": {"colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(os.path.dirname(__file__), "quantization_pipeline.ipynb")
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out, "with", len(cells), "cells")
