#!/usr/bin/env python3
"""Off-device functional check of requirement FA3 (correct result sets), revision; seed 42, no hardware values.
Output: stages_experiments/revision/fa3_filter_check.json.
Loads the UNMODIFIED prototype class DetectionDatabase (BSC_CV_ROOT/src/indexing/detection_db.py), fills it with
seeded synthetic rows (all 80 class ids, timestamps spread over 24 h, incl. exact boundary hits) and compares time, class and combined
filters with a brute-force Python reference (set of ids + sort order)."""
import importlib.util, os, random, json, tempfile, sys
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
THESIS = os.environ.get("THESIS_ROOT", os.path.join(REPO, "results", "reference"))
p = os.path.join(os.path.expanduser(os.environ.get("BSC_CV_ROOT", "~/code/bsc-cv")), "src", "indexing", "detection_db.py")
s = importlib.util.spec_from_file_location("ddb", p); m = importlib.util.module_from_spec(s); sys.modules["ddb"] = m; s.loader.exec_module(m)
rng = random.Random(42); N = 10000; T0 = 1.7e9; names = [f"class_{i:02d}" for i in range(80)]
d = tempfile.mkdtemp()
db = m.DetectionDatabase(os.path.join(d, "t.db")); rows = []
for i in range(N):
    c = rng.randrange(80); t = T0 + rng.randrange(86400)
    rows.append((i + 1, t, names[c]))
    db.insert(m.DetectionRecord(timestamp=t, model_name="x", variant="y", image_id=str(i), class_id=c, class_name=names[c], confidence=.5)) if i < 5 else None
db.insert_batch([m.DetectionRecord(timestamp=t, model_name="x", variant="y", image_id=str(i - 1), class_id=int(n[-2:]), class_name=n, confidence=.5) for i, t, n in rows[5:]])
res = dict(time=0, cls=0, combined=0); bad = 0; sizes = []
for q in range(1000):
    a = T0 + rng.randrange(86400); b = a + rng.choice([60, 300, 3600, 28800]); n = rng.choice(names)
    ref_t = {r[0] for r in rows if a <= r[1] <= b}; ref_c = {r[0] for r in rows if r[2] == n}
    got = db.query_by_time_window(a, b); ok1 = {r.id for r in got} == ref_t and [r.timestamp for r in got] == sorted(r.timestamp for r in got)
    g2 = db.query_by_class(n); ok2 = {r.id for r in g2} == ref_c
    g3 = db.query_combined(n, a, b); ok3 = {r.id for r in g3} == (ref_t & ref_c)
    res["time"] += ok1; res["cls"] += ok2; res["combined"] += ok3; sizes.append((len(got), len(g2), len(g3)))
out = dict(rows=N, queries_per_type=1000, exact_matches=res, result_sizes_min=[min(x[k] for x in sizes) for k in range(3)], result_sizes_max=[max(x[k] for x in sizes) for k in range(3)])
print(json.dumps(out)); json.dump(out, open(os.path.join(THESIS, "stages_experiments", "revision", "fa3_filter_check.json"), "w"), indent=1)
import shutil; db.conn.close(); shutil.rmtree(d)
