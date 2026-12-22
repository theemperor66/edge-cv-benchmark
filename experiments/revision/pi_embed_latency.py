#!/usr/bin/env python3
"""Latency of the text encoder on the Pi 5: all 114 probe queries (78 in-vocabulary, 36 out-of-vocabulary), 3 passes in random order, after one warm-up call; plus load time in a fresh process.
Usage on the Pi: python pi_embed_latency.py probe.json out.json"""
import json, random, sys, time, platform
t0 = time.perf_counter()
import fastembed, onnxruntime, sqlite3
from fastembed import TextEmbedding
t1 = time.perf_counter(); m = TextEmbedding(model_name="BAAI/bge-small-en-v1.5"); list(m.embed(["warmup"])); load = time.perf_counter() - t1
Q = json.load(open(sys.argv[1])); r = random.Random(42); L = []
rd = lambda p: open(p).read().strip()
T0 = int(rd("/sys/class/thermal/thermal_zone0/temp")) / 1000
for k in range(3):
    o = list(range(len(Q))); r.shuffle(o)
    for i in o: a = time.perf_counter(); v = list(m.embed([Q[i]])); L.append((k, i, 1000 * (time.perf_counter() - a)))
x = sorted(z[2] for z in L); vv = None
try:
    import sqlite_vec; c = sqlite3.connect(":memory:"); c.enable_load_extension(True); sqlite_vec.load(c); vv = c.execute("select vec_version()").fetchone()[0]
except Exception as e: vv = repr(e)
json.dump(dict(n=len(x), mean_ms=sum(x) / len(x), p50_ms=x[len(x) // 2], p95_ms=x[int(.95 * len(x))], min_ms=x[0], max_ms=x[-1], import_s=t1 - t0, load_s=load, governor=rd("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"), temp_start=T0, temp_end=int(rd("/sys/class/thermal/thermal_zone0/temp")) / 1000,
    versions=dict(python=platform.python_version(), fastembed=fastembed.__version__, onnxruntime=onnxruntime.__version__, sqlite=sqlite3.sqlite_version, vec_version=vv), samples=L), open(sys.argv[2], "w"))
