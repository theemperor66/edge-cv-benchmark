#!/usr/bin/env python3
"""Supervisor for the Pi session: waits for the running chain, kills a stuck session, resumes only missing steps, repeats lost follow-ups."""
import json, os, subprocess, time, sys
SD = os.path.expanduser("~/bsc-arbeit/stages_experiments/pi_session_2026-12-22"); SCR = os.path.expanduser("~/bsc-arbeit/scripts/revision/pi_session.py")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4", "pi@raspberrypi.local"]
RUN = ["uv", "run", "--no-project", "--with", "bleak", "--with", "cryptography", "--with", "pyserial", "--with", "numpy", "--with", "pandas", "python", "-u", SCR, SD]
def log(*a): print(time.strftime("%d %H:%M:%S"), *a, flush=True)
def sh(cmd, t=60):
    try: r = subprocess.run(cmd, capture_output=True, text=True, timeout=t); return r.returncode, r.stdout
    except Exception as e: return 99, str(e)
ROOT = os.environ.get("PI_ROOT") == "1"
def alive(p): return sh(["pgrep", "-f", p])[0] == 0
def age(f):
    try: return time.time() - os.path.getmtime(f"{SD}/{f}")
    except OSError: return 0
def reset():
    c = "pkill -f [p]i_worker_fixed; "
    if ROOT: c += "for c in /sys/devices/system/cpu/cpu[0-3]/cpufreq; do echo 2400000 | sudo -n tee $c/scaling_max_freq; done >/dev/null; "
    return sh(SSH + [c + "echo ok"])
def missing():
    S = []
    for l in open(f"{SD}/steps.jsonl"):
        try: S.append(json.loads(l))
        except ValueError: pass
    def done(n, **k):
        q = [s for s in S if s.get("ok") and all(s.get(a) == v for a, v in k.items())]
        return any(not s.get("flagged") for s in q) or len(q) >= n
    C = [("yolov8s", "fp32", "cf"), ("yolov8s", "fp32", "pypi"), ("yolov8s", "tflite", "cf"), ("yolov8s_ptq", "int8", "cf")]; M = {}
    for b in ("speedup", "speedup18"): M[b] = sum(not done(3, block=b, round=r, model=m, variant=v, py=p) for r in range(5) for m, v, p in C)
    M["threads12"] = sum(not done(3, block="threads12", round=r, model=m, variant=v, threads=n) for r in range(10) for m, v, n in (("yolov8s", "fp32", 3), ("yolov8s", "tflite", 3), ("yolov8s_ptq", "int8", 3), ("yolov8s", "fp32", 4)))  # replaces the 40 s "threads" block (stopped after 2 rounds, see b_threads12)
    M["indexing"] = sum(not done(3, block="indexing", cond=c, round=r, kind=k) for c in ("noise", "real") for r in range(10) for k in ("throughput", "indexing"))
    M["governor"] = sum(not done(3, block="governor", round=r, governor=g, kind="throughput") for r in range(5) for g in ("ondemand", "performance"))
    M["longrun"] = sum(not done(1, block=b, kind="indexing") for b in (("longrun", "longrun18") if ROOT else ("longrun",)))
    M["repeats"] = sum(not done(3, block="repeats", round=r, model=m) for r in range(3) for m in "yolov5n yolov5s yolov8n yolov8s yolo12n yolo12s rtdetr_l mobilenetv3_ssd yolo26n yolo26s".split())
    M["repeats_pypi"] = sum(not done(3, block="repeats_pypi", round=r, model=m) for r in range(3) for m in "mobilenetv3_ssd yolov5n yolov5s yolov8n yolov8s yolo12n yolo12s rtdetr_l yolo26n yolo26s".split())
    M["repeats_blas1"] = sum(not done(3, block="repeats_blas1", round=r, model=m) for r in range(3) for m in "mobilenetv3_ssd yolov8n yolov8s yolo12n yolo12s rtdetr_l yolo26n yolo26s".split())
    M["detr_short"] = sum(not done(3, block="detr_short", round=r, cond=c) for r in range(3) for c in ("default", "blas1", "pypi"))
    M["yolo26"] = sum(not done(3, block="yolo26", round=r, model=m, variant=v, threads=n) for r in range(5) for m in ("yolo26n", "yolo26s") for v, n in (("fp32", 3), ("tflite", 3), ("int8", 3), ("int8", 4)))
    if not ROOT:
        for b in ("speedup18", "governor"): M.pop(b)
    order = ["speedup", "indexing", "threads12", "longrun", "repeats_blas1", "repeats_pypi", "detr_short", "repeats", "yolo26", "speedup18", "governor"]
    return {k: M[k] for k in order if M.get(k)}
def watch(pattern):
    while alive(pattern):
        if alive("pi_session.py") and (age("steps.jsonl") > 3000 or age("power.csv") > 600 or age("pi_state.csv") > 600):
            log("STUCK, killing session", round(age("steps.jsonl")), round(age("power.csv")), round(age("pi_state.csv"))); sh(["pkill", "-f", "revision/pi_session.py"]); time.sleep(5); reset()
        time.sleep(30)
if "--check" in sys.argv: print("missing:", missing()); sys.exit()
log("supervisor started; missing", missing()); watch("pi_chain.sh|revision/pi_session.py"); log("running session ended; missing", missing())
for n in range(20):
    LOG = time.strftime("session_%d_%H%M%S.log"); NOM = n >= 8  # after eight failed resumes: finish the timing data without the meter
    m = missing()
    if not m: break
    if sh(SSH + ["true"])[0]: log("Pi not reachable, waiting"); time.sleep(300); continue
    reset(); log("resume", n, m)
    with open(f"{SD}/{LOG}", "w") as fh: p = subprocess.Popen(RUN + list(m), env={**os.environ, **({"PI_NO_METER": "1"} if NOM else {})}, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    while p.poll() is None:
        if age("steps.jsonl") > 3000 or (not NOM and age("power.csv") > 600 and age(LOG) > 600): log("STUCK, killing"); sh(["pkill", "-f", "revision/pi_session.py"]); p.kill(); time.sleep(5); reset(); break
        time.sleep(30)
    log("resume ended rc", p.poll()); time.sleep(60)
PRE = "cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor; cd ~/bsc-cv; "
E = {"pi_sqlite_scaling.csv": "~/miniconda3/envs/bsc-cf/bin/python scripts/pi_sqlite_scaling.py --code-root ~/bsc-cv --workdir ~/bsc-cv/results/scaling --out ~/pi_sqlite_scaling.csv",
     "pi_sqlite_scaling_1e6.csv": "~/miniconda3/envs/bsc-cf/bin/python scripts/pi_sqlite_scaling.py --code-root ~/bsc-cv --sizes 1000000 --batch 5000 --workdir ~/bsc-cv/results/scaling --out ~/pi_sqlite_scaling_1e6.csv"}
for e in ("cf", "cv"): E[f"pi_clip_latency_{e}.csv"] = ("OPENBLAS_NUM_THREADS=1 " if e == "cf" else "") + f"~/miniconda3/envs/bsc-{e}/bin/python scripts/pi_clip_latency.py --images ~/bsc-cv/coco200 --reps 5 --duration 20 --out ~/pi_clip_latency_{e}.csv"
for f, c in E.items():
    for n in range(4):
        if os.path.exists(f"{SD}/{f}") and os.path.getsize(f"{SD}/{f}") > 200: break
        log("follow-up", f, "attempt", n); rc, out = sh(SSH + [PRE + c + " 2>&1 | tail -15"], 10800); log(rc, out[-900:]); sh(["scp", "-q", "-o", "BatchMode=yes", f"pi@raspberrypi.local:{f}", SD + "/"]); time.sleep(20)
for e in ("condaforge", "pypi"): sh(["scp", "-q", "-o", "BatchMode=yes", f"pi@raspberrypi.local:pi_freeze_{e}.txt", SD + "/"])
reset()
if ROOT: sh(SSH + ["for c in /sys/devices/system/cpu/cpu[0-3]/cpufreq; do echo ondemand | sudo -n tee $c/scaling_governor; done >/dev/null"])
log("SUPERVISOR_DONE missing", missing(), "files", sorted(os.listdir(SD)))
