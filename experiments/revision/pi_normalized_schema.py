#!/usr/bin/env python3
"""Check of the recommended normalised schema on the 1e6-row database: one vector per CLASS (80 rows) + composite index (class_name, timestamp).
Query = exact k-NN over the class table (k = 1), then the newest 100 detections of that class. Usage: pi_normalized_schema.py <db> <out.csv>"""
import csv, os, sqlite3, sys, time
import numpy as np
db, out = sys.argv[1:3]; c = sqlite3.connect(db); c.enable_load_extension(True); c.load_extension(os.path.expanduser("~/sv/portable/vec0"))
t = time.time(); c.execute("CREATE INDEX IF NOT EXISTS idx_class_ts ON detections(class_name, timestamp)"); c.commit(); print("index_s", round(time.time() - t, 1), flush=True)
cls = [r[0] for r in c.execute("SELECT DISTINCT class_name FROM detections")]
c.execute("DROP TABLE IF EXISTS class_vec"); c.execute("CREATE VIRTUAL TABLE class_vec USING vec0(embedding float[384])")
vec = {}
for i, k in enumerate(cls, 1):
    vec[k] = c.execute("SELECT v.embedding FROM vec_items v WHERE v.rowid = (SELECT id FROM detections WHERE class_name = ? LIMIT 1)", (k,)).fetchone()[0]
    c.execute("INSERT INTO class_vec(rowid, embedding) VALUES (?, ?)", (i, vec[k]))
c.commit(); n = c.execute("SELECT count(*) FROM detections").fetchone()[0]; rng = np.random.default_rng(42); rows = []
for rep in range(3):
    L = []; ok = 0; hits = 0
    for k in [cls[i] for i in rng.integers(0, len(cls), 50)]:
        t = time.perf_counter()
        rid = c.execute("SELECT rowid FROM class_vec WHERE embedding MATCH ? AND k = 1", (vec[k],)).fetchone()[0]
        r = c.execute("SELECT * FROM detections WHERE class_name = ? ORDER BY timestamp DESC LIMIT 100", (cls[rid - 1],)).fetchall()
        L.append((time.perf_counter() - t) * 1e3); ok += cls[rid - 1] == k; hits += len(r)
    rows.append(dict(n=n, classes=len(cls), rep=rep, runs=50, mean_ms=np.mean(L), median_ms=np.median(L), p95_ms=np.percentile(L, 95), max_ms=max(L), correct_class=ok, mean_hits=hits / 50)); print(rows[-1], flush=True)
w = csv.DictWriter(open(out, "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows); print("NORM_DONE")
