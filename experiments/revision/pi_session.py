#!/usr/bin/env python3
"""Pi session of 22 December 2026 (host side). One continuous power log; every step is one worker process on the Pi whose
window [start,end] is cut out of that log afterwards. Conditions are interleaved and their order alternates between rounds.
Validity rule, fixed before data collection: the Pi firmware flags (vcgencmd get_throttled, bits 0-3: undervoltage, frequency cap,
throttling, soft temperature limit) and the real ARM clock are logged at 1 Hz. A window with any active flag is marked
(flagged=true) and repeated up to 2 times; all attempts stay in steps.jsonl. Every window starts at <= 54 C (max. 300 s wait).
Design change after the first two windows (kept in aborted_first_start/): 60 s windows starting at <= 60 C reached the 80 C soft limit at
2.4 GHz. Short blocks at 2.4 GHz therefore use 40 s windows; 1.8 GHz blocks use 60 s; sustained operation is measured by the longrun blocks.
Usage: pi_session.py <out_dir> <block> [<block> ...]   blocks: smoke smoke18 speedup threads threads12 speedup18* indexing governor longrun repeats phase1smoke phase1 newint8 proto
Needs: bleak (or the meter on USB), BSC_CV_ROOT. Blocks marked * and the governor block need PI_ROOT=1. Output: steps.jsonl, power.csv, pi_state.csv."""
import os, sys, json, time, glob, subprocess, threading, csv
CODE = os.path.expanduser(os.environ.get("BSC_CV_ROOT", "~/code/bsc-cv")); sys.path.insert(0, CODE)
HOST = "pi@raspberrypi.local"; SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4", HOST]
ENVS = {"s1": "~/miniconda3/envs/bsc-s1/bin/python", "cf": "~/miniconda3/envs/bsc-cf/bin/python", "pypi": "~/miniconda3/envs/bsc-cv/bin/python"}  # conda-forge build (as in June) / PyPI wheel, both PyTorch 2.7.0
PY = ENVS["cf"]; OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
def pi(cmd, timeout=60): return subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=timeout)
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def offset():
    v = []
    for _ in range(5):
        a = time.time(); r = pi("date +%s.%N"); b = time.time(); v.append((b - a, float(r.stdout) - (a + b) / 2))
    return min(v)[1]
class Power(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True); usb = sorted(glob.glob("/dev/cu.usbmodem*"))
        if usb:
            from edgebench.power.tc66c_serial import TC66CSerialMeter; self.m = TC66CSerialMeter(port=usb[0]); self.kind = "usb"
        else:
            from edgebench.power.tc66c_ble import TC66CBleMeter; self.m = TC66CBleMeter(); self.kind = "ble"
        ok = False
        for n in range(5):
            try: ok = bool(self.m.connect())
            except Exception as e: log("connect error", type(e).__name__)
            if ok: break
            log("meter not found, retry", n); time.sleep(20)
        if not ok:
            if os.environ.get("PI_NO_METER") != "1": raise SystemExit("meter not available")
            log("CONTINUING WITHOUT METER: timing only"); self.kind = "none"
        self.n = 0; self.on = True
    def run(self):
        new = not os.path.exists(f"{OUT}/power.csv")
        with open(f"{OUT}/power.csv", "a", newline="") as fh:
            w = csv.writer(fh)
            if new: w.writerow(["t_host", "power_w", "voltage_v", "current_a", "link"])
            last = time.time()
            while self.on:
                try: d = self.m.read_tc66c_data()
                except Exception: d = None
                if d: last = time.time()
                elif time.time() - last > 30:
                    log("meter silent, reconnecting")
                    try: self.m.disconnect()
                    except Exception: pass
                    try: self.m.connect()
                    except Exception as e: log("reconnect failed", type(e).__name__)
                    last = time.time()
                if d and d.power_w > 0.3: w.writerow([f"{d.timestamp:.3f}", f"{d.power_w:.4f}", f"{d.voltage_v:.4f}", f"{d.current_a:.5f}", self.kind]); fh.flush(); self.n += 1
                time.sleep(0.05)
ROOT = os.environ.get("PI_ROOT") == "1"  # set only if the owner granted sudo for this run; without it no sudo call is made
def governor(g):
    """Sets the governor if root was granted; always records the governor that is really active."""
    global GOV; cur = lambda: pi("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").stdout.strip()
    if ROOT and cur() != g: pi(f"echo {g} | sudo -n tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null")
    GOV = cur()
    if GOV != g: log("WARNING governor is", GOV, "instead of", g)
def state():
    v = []
    for l in open(f"{OUT}/pi_state.csv"):
        q = l.strip().split(",")
        if len(q) == 5:
            try: v.append((float(q[0]), int(q[1]) / 1000, int(q[2]), int(q[3], 16), int(q[4])))
            except ValueError: pass
    return v
def cool(limit=54.0, max_wait=300):
    a = time.time()
    while time.time() - a < max_wait:
        v = state()
        if (not v or time.time() + OFF - v[-1][0] > 20): log("state monitor restarted"); mon.kill(); start_mon(); time.sleep(4); continue
        if v[-1][1] <= limit: break
        time.sleep(3)
    return round(time.time() - a, 1)
def window_state(t0, t1):
    v = [x for x in state() if t0 <= x[0] <= t1]
    if not v: return dict(flagged=None)
    c = [x[4] / 1e6 for x in v]
    return dict(hard_flag=any(x[3] & 0x7 for x in v), soft_limit=any(x[3] & 0x8 for x in v), flagged=any(x[3] & 0xF for x in v), n_flagged=sum(bool(x[3] & 0xF) for x in v), n_state=len(v), temp_start=v[0][1], temp_max=max(x[1] for x in v), arm_mhz_mean=round(sum(c) / len(c), 1), arm_mhz_min=round(min(c), 1))
def rec(**k):
    if k.get("kind") == "idle": k.update(window_state(k["t0"], k["t1"]))
    k.update(governor=GOV, clock_offset_s=OFF)
    with open(f"{OUT}/steps.jsonl", "a") as fh: fh.write(json.dumps(k) + "\n")
def idle(sec=40, settle=25, **k):
    if done_before("idle", **k, **({"governor": GOV} if k.get("block") == "governor" else {})): return
    time.sleep(settle); a = time.time(); time.sleep(sec); rec(kind="idle", t0=a + OFF, t1=time.time() + OFF, **k); log("idle done")
def done_before(kind, attempts=1, **k):
    """Resume support: a step counts as complete if it has an unflagged valid window or all its attempts were used."""
    try: q = [json.loads(l) for l in open(f"{OUT}/steps.jsonl")]
    except FileNotFoundError: return False
    k = {**k, "kind": kind}; q = [s for s in q if all(s.get(a) == v for a, v in k.items())]
    if kind == "idle": return bool(q)
    return any(s.get("ok") and not s.get("flagged") for s in q) or sum(bool(s.get("ok")) for s in q) >= attempts
def work(*a, attempts=3, **k):
    key = {x: k[x] for x in ("block", "round", "cond", "py", "threads") if x in k}
    if k.get("block") == "governor": key["governor"] = GOV
    if done_before(a[0], attempts, model=a[1], variant=a[2], **key): return None
    for n in range(attempts):
        w = cool(); d, bad = work_once(*a, attempt=n, cool_wait_s=w, **k)
        if not bad: break
    return d
def work_once(task, model, variant, dur, w=640, h=640, extra="", env="", warm=5, py="cf", **k):
    cmd = f"cd ~/bsc-cv && {env} {ENVS[py]} -u scripts/pi_worker_fixed.py --task {task} --model {model} --variant {variant} --width {w} --height {h} --duration {dur} --warmup-iters {warm} --emit-samples {extra}"
    try: r = subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=dur + 420); d = json.loads(r.stdout.strip().split("\n")[-1])
    except Exception as e: d = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
    t = d.get("timing", {}); inf = d.get("inference", {}); ix = d.get("indexing", {})
    time.sleep(1.5); ws = window_state(t.get('start_time_unix') or 0, t.get('end_time_unix') or 0)
    rec(kind=task, model=model, variant=variant, ok=d.get("ok"), error=d.get("error"), t0=t.get("start_time_unix"), t1=t.get("end_time_unix"), window_s=t.get("measurement_duration_sec"),
        threads_used=inf.get("threads"), n=inf.get("num_inferences"), fps=inf.get("inference_rate"), records=ix.get("num_detections"), db_size_mb=ix.get("db_size_mb"), samples_ms=d.get("latency_samples_ms") or inf.get("latencies_ms"), res=f"{w}x{h}", env=env, extra=extra, py=py, **ws, **k)
    log(task, model, variant, py, k, "fps", None if not inf else round(inf["inference_rate"], 3), "rec", ix.get("num_detections"), "FLAGGED" if ws.get("flagged") else "", ws.get("temp_max"), ws.get("arm_mhz_mean"), d.get("error", "")); return d, bool(ws.get("flagged")) or not d.get("ok")
# database on the SD card: /tmp is a RAM disk (tmpfs) on this OS and would hide the storage cost
IDX = "--vector-dim 384 --batch-size 32 --reset-db --db-path results/bench.db"
CONDS = [("yolov8s", "fp32", "cf"), ("yolov8s", "fp32", "pypi"), ("yolov8s", "tflite", "cf"), ("yolov8s_ptq", "int8", "cf")]
def b_speedup():
    governor("performance")
    for r in range(5):
        idle(block="speedup", round=r)
        for m, v, p in CONDS[r % 4:] + CONDS[:r % 4]: work("throughput", m, v, 40, py=p, block="speedup", round=r); time.sleep(8)
def maxfreq(khz):
    cur = lambda: pi("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq").stdout.strip()
    if ROOT and cur() != str(khz): pi(f"echo {khz} | sudo -n tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq >/dev/null")
    assert cur() == str(khz), "scaling_max_freq not set (root needed)"; log("max freq", khz)
def b_threads():
    """Equal thread counts at 2.4 GHz: LiteRT with 3 threads (the PyTorch default under Ultralytics) and PyTorch with 4."""
    governor("performance"); C = [("yolov8s", "fp32", 3), ("yolov8s", "tflite", 3), ("yolov8s_ptq", "int8", 3), ("yolov8s", "fp32", 4)]
    for r in range(5):
        idle(block="threads", round=r)
        for m, v, n in C[r % 4:] + C[:r % 4]: work("throughput", m, v, 40, env=f"BENCH_THREADS={n}", block="threads", round=r, threads=n); time.sleep(8)
def b_threads12():
    """Same comparison as b_threads with 12 s windows and 10 rounds. Reason (fixed before this block ran, based on firmware flags only): in the
    40 s windows FP32 LiteRT/3 threads reached the 80 C soft limit after 21-26 s (6 of 6) and FP32 PyTorch/4 threads after 13-15 s (3 of 3)."""
    governor("performance"); C = [("yolov8s", "fp32", 3), ("yolov8s", "tflite", 3), ("yolov8s_ptq", "int8", 3), ("yolov8s", "fp32", 4)]
    for r in range(10):
        if r % 2 == 0: idle(block="threads12", round=r)
        for m, v, n in C[r % 4:] + C[:r % 4]: work("throughput", m, v, 12, env=f"BENCH_THREADS={n}", block="threads12", round=r, threads=n); time.sleep(5)
def b_speedup18():
    """Same four variants at 1.8 GHz: FP32 LiteRT triggers undervoltage throttling at 2.4 GHz with this supply."""
    governor("performance"); maxfreq(1800000)
    try:
        for r in range(5):
            idle(block="speedup18", round=r)
            for m, v, p in CONDS[r % 4:] + CONDS[:r % 4]: work("throughput", m, v, 60, py=p, block="speedup18", round=r); time.sleep(8)
    finally: maxfreq(2400000)
def b_smoke18():
    governor("performance"); maxfreq(1800000)
    try:
        for m, v, p in CONDS: work("throughput", m, v, 10, warm=2, py=p, block="smoke18")
    finally: maxfreq(2400000)
def b_smoke():
    governor("performance"); idle(6, 2, block="smoke")
    for m, v, p in CONDS: work("throughput", m, v, 6, warm=2, py=p, block="smoke")
    work("indexing", "yolov8s_ptq", "int8", 6, extra=IDX, warm=2, env="BENCH_IMAGES=~/bsc-cv/bench_images", block="smoke")
    for m in "yolov5n yolov5s yolov8n yolo12n yolo12s rtdetr_l".split(): work("throughput", m, "fp32", 6, warm=2, block="smoke")
def b_indexing():
    governor("performance")
    for cond, env in (("noise", ""), ("real", "BENCH_IMAGES=~/bsc-cv/bench_images")):
        for r in range(10):
            if r % 5 == 0: idle(block="indexing", cond=cond, round=r)
            P = [("throughput", ""), ("indexing", IDX)]
            for pos, (t, x) in enumerate(P if r % 2 == 0 else P[::-1]): work(t, "yolov8s_ptq", "int8", 40, extra=x, env=env, block="indexing", cond=cond, round=r, pos=pos); time.sleep(8)
def b_governor():
    for r in range(5):
        for g in (("ondemand", "performance") if r % 2 == 0 else ("performance", "ondemand")):
            governor(g); idle(block="governor", round=r); work("throughput", "yolov8s", "fp32", 40, block="governor", round=r)
def b_longrun():
    """30 min of continuous indexing, once at 2.4 GHz and once capped at 1.8 GHz; no repetition, throttling is the measured effect."""
    governor("performance")
    for khz, name in ((2400000, "longrun"),) + (((1800000, "longrun18"),) if ROOT else ()):
        maxfreq(khz)
        try: idle(60, block=name); work("indexing", "yolov8s_ptq", "int8", 1800, attempts=1, extra=IDX, env="BENCH_IMAGES=~/bsc-cv/bench_images", block=name)
        finally: maxfreq(2400000)
def b_repeats_pypi():
    """Same models with the PyPI wheel of PyTorch 2.7.0 (added after the build effect on YOLOv8s was found): does the ranking hold?"""
    governor("performance"); M = "mobilenetv3_ssd yolov5n yolov5s yolov8n yolov8s yolo12n yolo12s rtdetr_l yolo26n yolo26s".split()
    for r in range(3):
        idle(block="repeats_pypi", round=r)
        for m in (M if r % 2 == 0 else M[::-1]): work("throughput", m, "fp32", 30, py="pypi", block="repeats_pypi", round=r); time.sleep(8)
def b_repeats_blas1():
    """conda-forge build with OPENBLAS_NUM_THREADS=1. Reason: that build links the pthreads variant of OpenBLAS, whose own threads compete with
    PyTorch's OpenMP threads in matrix products; attention models slow down by a factor of 4-6 (blasdiag.log), convolution models do not."""
    governor("performance"); M = "mobilenetv3_ssd yolov8n yolov8s yolo12n yolo12s rtdetr_l yolo26n yolo26s".split()
    for r in range(3):
        idle(block="repeats_blas1", round=r)
        for m in (M if r % 2 == 0 else M[::-1]): work("throughput", m, "fp32", 30, env="OPENBLAS_NUM_THREADS=1", block="repeats_blas1", round=r); time.sleep(8)
def b_detr_short():
    """DETR (4 threads, transformers) reaches the 80 C soft limit 10-13 s into a 30 s window (3 of 3): 12 s windows, 2 warm-up iterations."""
    governor("performance"); C = [("default", "cf", ""), ("blas1", "cf", "OPENBLAS_NUM_THREADS=1"), ("pypi", "pypi", "")]
    for r in range(3):
        idle(block="detr_short", round=r)
        for c, p, e in C[r:] + C[:r]: work("throughput", "detr", "fp32", 12, warm=2, env=e, py=p, block="detr_short", cond=c, round=r); time.sleep(8)
def b_yolo26():
    """Runtime vs. precision for YOLO26n/s (12 s windows). FP32 LiteRT exported with end2end=False: same 84x8400 head as the INT8 files."""
    governor("performance"); C = [(m, v, n) for m in ("yolo26n", "yolo26s") for v, n in (("fp32", 3), ("tflite", 3), ("int8", 3), ("int8", 4))]
    for r in range(5):
        idle(block="yolo26", round=r)
        for m, v, n in C[r:] + C[:r]: work("throughput", m, v, 12, env=f"BENCH_THREADS={n} OPENBLAS_NUM_THREADS=1", block="yolo26", round=r, threads=n); time.sleep(5)
def b_repeats():
    """Stage-1 conditions (ondemand, conda-forge build) for a sample of models, 3 rounds: spread between runs."""
    governor("ondemand" if ROOT else "performance"); M = os.environ.get("MODELS", "yolov5n yolov5s yolov8n yolov8s yolo12n yolo12s rtdetr_l mobilenetv3_ssd yolo26n yolo26s").split()
    for r in range(3):
        idle(block="repeats", round=r)
        for m in (M if r % 2 == 0 else M[::-1]): work("throughput", m, "fp32", 40, block="repeats", round=r); time.sleep(8)
# --- Clean rerun of stage 1 (protocol: see README) ---------------------------------------------------------------
# Differences from the blocks above: one environment (PyPI wheel) and 3 threads for every model, randomised order written to a file before the start, temperature gate AFTER
# loading and warm-up, letterboxed COCO images, latency and energy from the same window. Validity, fixed before the start: a window is invalid if undervoltage, frequency cap or
# throttling was active, the mean real clock was below 99.5 % of 2400 MHz, governor or thread count were wrong, or it started above the gate. The soft-limit bit alone is only marked.
PH1 = {"mobilenetv3_ssd": 320, "mobilevitv2_ssd_0.5": 320, "mobilevitv2_ssd_1.0": 320, "yolov5n": 640, "yolov5s": 640, "yolov8n": 640, "yolov8s": 640, "yolo_nas_s": 640, "yolo12n": 640, "yolo12s": 640, "detr": 640, "rtdetr_l": 640, "vitdet_b": 512}
# Correction at 13:05 on 22 Dec, after 7 windows: the start temperature is the last reading before START; the first reading inside the window already contains about 1 s of load.
GATE, WARM = 60.0, {"detr": 2, "rtdetr_l": 2, "vitdet_b": 1}
def need_performance():
    governor("performance")
    if GOV != "performance": raise SystemExit(f"governor is {GOV}: set performance first (root), nothing was measured")
def gated(model, variant, dur, size, threads=3, py="s1", attempts=2, extra="", gate=None, **k):
    gate = gate or GATE
    if done_before("gated", attempts, model=model, variant=variant, **{x: k[x] for x in ("block", "round", "cond", "threads") if x in k}): return
    env = f"BENCH_THREADS={threads} OPENBLAS_NUM_THREADS=1 BENCH_IMAGES=~/bsc-cv/bench_lb{size}"
    cmd = f"cd ~/bsc-cv && {env} {ENVS[py]} -u scripts/pi_worker_fixed.py --task throughput --model {model} --variant {variant} --width {size} --height {size} --duration {dur} --warmup-iters {WARM.get(model, 5)} --emit-samples --await-start {extra}"
    for n in range(attempts):
        d, w, gt = {}, None, None; p = subprocess.Popen(SSH + [cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True); dead = threading.Timer(900, p.kill); dead.start(); err = []
        try:
            for l in p.stderr:
                err.append(l)
                if "__READY__" in l: break
            w = cool(gate); gt = state()[-1][1]; drain = threading.Thread(target=lambda: err.extend(p.stderr), daemon=True); drain.start(); p.stdin.write("START\n"); p.stdin.flush(); p.stdin.close(); d = json.loads(p.stdout.read().strip().split("\n")[-1])
        except Exception as e: d = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:120]} | {''.join(err)[-300:]}"}
        finally: dead.cancel(); p.stdout.close(); p.wait()
        t, inf = d.get("timing", {}), d.get("inference", {}); time.sleep(1.5); ws = window_state(t.get("start_time_unix") or 0, t.get("end_time_unix") or 0)
        why = [m for m, b in (("failed", not d.get("ok")), ("no state data", ws.get("flagged") is None), ("undervoltage/cap/throttling", ws.get("hard_flag")), ("clock < 99.5 %", (ws.get("arm_mhz_mean") or 0) < 2388), ("threads", inf.get("threads") != threads), ("start temperature", (gt or 99) > gate)) if b]
        rec(kind="gated", model=model, variant=variant, ok=d.get("ok"), error=d.get("error"), valid=not why, invalid_reason=why, t0=t.get("start_time_unix"), t1=t.get("end_time_unix"), window_s=t.get("measurement_duration_sec"), n=inf.get("num_inferences"), fps=inf.get("inference_rate"),
            samples_ms=inf.get("latencies_ms"), threads_used=inf.get("threads"), detections_per_image=inf.get("detections_per_image"), res=f"{size}x{size}", env=env, py=py, attempt=n, gate_wait_s=w, gate_temp=gt, **{**ws, "flagged": bool(why)}, threads=threads, **k)
        log("gated", model, variant, k, "n", inf.get("num_inferences"), "fps", inf.get("inference_rate") and round(inf["inference_rate"], 3), "VALID" if not why else why, ws.get("temp_start"), ws.get("temp_max"), ws.get("arm_mhz_mean"), (d.get("error") or "")[-200:])
        if not why: break
def phase1(rounds):
    import random; need_performance(); f = f"{OUT}/phase1_order.json"; M = [m for m in PH1 if m == "yolo_nas_s" or m not in os.environ.get("SKIP", "").split()]  # yolo_nas_s failed in the smoke block because of a truncated weight file; tested by hand after the correct file was sent
    if not os.path.exists(f): R = random.Random(20261222); json.dump([R.sample(M, len(M)) for _ in range(3)], open(f, "w"), indent=1)
    O = json.load(open(f)); log("order fixed in", f)
    for r in rounds:
        need_performance(); idle(40, block="phase1", round=r)
        for m in O[r]:
            if m == "vitdet_b": gated(m, "fp32", 5, PH1[m], attempts=1, gate=50.0 if r == 0 else 55.0, block="phase1", round=r); continue  # 50 C took 5 min to reach in round 0, 55 C about 80 s; 1 inference (about 32 s) heats the SoC from 60 to 84 C (smoke block): cooler start, no repeats
            gated(m, "fp32", 20, PH1[m], block="phase1", round=r)
        gated("yolov8n", "fp32", 20, 640, block="phase1", round=r, cond="anchor")
    idle(40, block="phase1", round=max(rounds), cond="end")
def b_phase1smoke():
    """Every model once, 1 window: does it load, which network input size, how many threads? No result enters the thesis."""
    need_performance()
    for m in ("yolo_nas_s", "mobilevitv2_ssd_0.5", "mobilevitv2_ssd_1.0", "vitdet_b", "detr"): gated(m, "fp32", 3, PH1[m], attempts=1, block="phase1smoke")  # new or changed on the Pi; the others ran there last night
def b_phase1(): phase1((0, 1, 2))                                        # 3 rounds in one boot, fixed before the first window (planned: 5 rounds in two boots; shortened for time)
def b_newint8():
    """New conversions (bench_int8/): FP32 LiteRT, dynamic range and static INT8 of five models, 3 threads, 12 s windows (shortened before the first window, for time), 3 randomised rounds; the file measured in June as anchor.
    detections_per_image shows whether a file or kernel silently returns nothing (LiteRT 2.1.2 with XNNPACK does so on the Mac for static attention models)."""
    import random; need_performance(); C = [(m, v) for m in "yolov8n yolov8s yolo12n yolo12s yolo26s".split() for v in ("fp32", "dyn", "static")]; R = random.Random(20261223)
    for r in range(3):
        o = R.sample(C, len(C)); idle(40, block="newint8", round=r)
        for m, v in o: gated(f"new_{m}_{v}", "int8", 12, 640, py="pypi", block="newint8", round=r)
        gated("yolov8s_ptq", "int8", 12, 640, py="pypi", block="newint8", round=r, cond="anchor")
def b_mmfp():
    """Static INT8 of the attention models with only the matrix products (BATCH_MATMUL) in float: workaround for the failing INT8 kernel found in block newint8. 3 threads, 12 s, 3 rounds, yolov8s static as anchor."""
    import random; need_performance(); R = random.Random(20261224); M = ["new_yolo12n_mmfp", "new_yolo12s_mmfp", "new_yolo26s_mmfp", "new_yolov8s_static"]
    for r in range(3):
        idle(40, block="mmfp", round=r)
        for m in R.sample(M, len(M)): gated(m, "int8", 12, 640, py="pypi", block="mmfp", round=r)
def b_proto():
    """Integrated prototype (queue, writer thread, normalised schema, reject rule in the query path): detect / sync / async / async+query with 10^5 rows, async+query with 10^6 rows."""
    need_performance(); C = ["detect", "sync", "async", "async+query"]
    for r in range(3):
        idle(40, block="proto", round=r)
        for m, n in [(x, 100000) for x in C[r % 4:] + C[:r % 4]] + ([("async+query", 1000000)] if r < 1 else []):
            if done_before("proto", 1, mode=m, prefill=n, round=r): continue
            w = cool(GATE); f = f"results/proto_{m.replace('+', '_')}_{n}_{r}.json"
            q = pi(f"cd ~/bsc-cv && OPENBLAS_NUM_THREADS=1 {ENVS['pypi']} -u scripts/integrated_prototype.py --mode {m} --db results/proto.db --out {f} --labels bench_int8/coco80.json --detector int8_models/yolov8s_ptq_int8.tflite --images 'bench_lb640/*.jpg' --threads 4 --duration 25 --qps 1 --prefill {n} >/dev/null 2>/tmp/proto.err; cat {f}; rm -f results/proto.db*", timeout=900)
            try: d = json.loads(q.stdout)
            except Exception as e: d = {"error": f"{type(e).__name__} {pi('tail -c 300 /tmp/proto.err').stdout}"}
            time.sleep(1.5); ws = window_state(d.get("t0_unix") or 0, d.get("t1_unix") or 0); rec(kind="proto", mode=m, prefill=n, round=r, block="proto", ok="fps" in d, t0=d.get("t0_unix"), t1=d.get("t1_unix"), gate_wait_s=w, result=d, **ws)
            log("proto", m, n, r, "fps", d.get("fps") and round(d["fps"], 3), "query", (d.get("query_total_ms") or {}).get("p95"), "stored", d.get("records_stored"), "wrong", d.get("class_queries_wrong"), d.get("error", ""), ws.get("temp_max"), ws.get("arm_mhz_mean"))
def b_y26():
    """INVALID, kept for the record: YOLO26 with Ultralytics 8.3.250, which does not know its detection head (about 1 instead of 4.4 detections per image)."""
    raise SystemExit("use y26v")
def b_y26v():
    """FP32 reference of YOLO26n/s in PyTorch with the protocol of block phase1 (3 threads, real images, 20 s windows, gate 60 C, 3 rounds), Ultralytics 8.4.74 from ~/ul84; YOLOv8n as control."""
    need_performance(); M = ["yolo26n", "yolo26s", "yolov8n"]; E = ENVS["s1"]; ENVS["s1"] = E.replace("~/", "PYTHONPATH=$HOME/ul84 ~/", 1)
    for r in range(3):
        idle(30, block="y26v", round=r)
        for m in M[r:] + M[:r]: gated(m, "fp32", 20, 640, block="y26v", round=r)
    ENVS["s1"] = E
pi("pkill -f [p]i_worker_fixed; pkill -f [s]caling_cur_freq"); OFF = offset(); GOV = "?"; log("clock offset Pi-host", round(OFF, 3), "s")
P = Power(); P.start(); log("meter", P.kind)
def start_mon():
    global mon
    mon = subprocess.Popen(SSH + ["while :; do echo $(date +%s.%N),$(cat /sys/class/thermal/thermal_zone0/temp),$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq),$(vcgencmd get_throttled | cut -d= -f2),$(vcgencmd measure_clock arm | cut -d= -f2); sleep 1; done"], stdout=open(f"{OUT}/pi_state.csv", "a"), stderr=subprocess.DEVNULL)
start_mon()
time.sleep(4); RC = 1
try:
    for b in sys.argv[2:]: log("=== block", b); globals()["b_" + b]()
    RC = 0
except BaseException:
    import traceback; traceback.print_exc(); sys.stderr.flush()
finally:
    P.on = False; mon.kill();
    if ROOT: pi("echo 2400000 | sudo -n tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq; echo ondemand | sudo -n tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor")
    subprocess.run(SSH + ["pkill -f scaling_cur_freq"], capture_output=True); rec(kind="end", t0=time.time() + OFF, power_readings=P.n, failed_reads=getattr(P.m, "failed_reads", None)); log("SESSION_END", P.n, "power readings")
    os._exit(RC)
