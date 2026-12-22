#!/usr/bin/env python3
"""Exact k-NN latency of the prototype query for two builds of sqlite-vec 0.1.0 (portable C vs. NEON), same database file.
Reason: the Pi session compiled sqlite-vec from source without -DSQLITE_VEC_ENABLE_NEON (no ARM64 package of 0.1.0 exists).
Usage: pi_vec_neon.py <out.csv> <db> [<db> ...]   expects ~/sv/portable/vec0.so and ~/sv/neon/vec0.so; build line for NEON:
  gcc -O3 -fPIC -shared -flax-vector-conversions -mcpu=cortex-a76 -DSQLITE_VEC_ENABLE_NEON -I<env>/include sqlite-vec.c -o neon/vec0.so -lm"""
import csv, os, sqlite3, sys, time
import numpy as np
H = os.path.expanduser("~/sv/"); RUNS = 50; rows = []
rng = np.random.default_rng(42); Q = []
for _ in range(RUNS):  # same query vectors as src.indexing.query_benchmark
    v = rng.random(384, dtype=np.float32); Q.append((v / np.linalg.norm(v)).astype(np.float32).tobytes())
SQL = """SELECT d.*, v.distance FROM vec_items v JOIN detections d ON v.rowid = d.id WHERE v.embedding MATCH ? AND k = ? ORDER BY v.distance"""
for db in sys.argv[2:]:
    for rep in range(3):
        for name in (("portable", "neon") if rep % 2 == 0 else ("neon", "portable")):
            c = sqlite3.connect(f"file:{db}?mode=ro", uri=True); c.enable_load_extension(True); c.load_extension(f"{H}{name}/vec0")
            n = c.execute("SELECT count(*) FROM detections").fetchone()[0]
            for k in (10, 50):
                c.execute(SQL, (Q[0], k)).fetchall(); L = []; ids = []
                for q in Q[: RUNS if n <= 200000 else 10]:
                    t = time.perf_counter(); r = c.execute(SQL, (q, k)).fetchall(); L.append((time.perf_counter() - t) * 1e3); ids.append([round(x[-1], 4) for x in r])
                rows.append(dict(n=n, build=name, rep=rep, k=k, mean_ms=np.mean(L), median_ms=np.median(L), p95_ms=np.percentile(L, 95), runs=len(L), hits=np.mean([len(i) for i in ids]), checksum=round(float(np.sum([np.sum(i) for i in ids])), 2)))
                print(n, name, rep, k, round(rows[-1]["mean_ms"], 2), "ms", rows[-1]["checksum"], flush=True)
            c.close()
w = csv.DictWriter(open(sys.argv[1], "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
