#!/usr/bin/env python3
"""Which write path did the Stage-3 runs exercise? (revision, off-device, deterministic)

SQLite files are platform-independent, so the logged database sizes identify the insert configuration. The script replays
the prototype's own DetectionDatabase.insert_batch() (BSC_CV_ROOT/src/indexing/detection_db.py) with the logged number of
records in three configurations and compares file sizes with the logged ones:
  A  metadata only              (--vector-dim 0, the default of run_automated.py)
  B  metadata + embedding BLOB  (vectors in the relational row; sqlite-vec extension not active)
  C  metadata + BLOB + vec0     (sqlite-vec active: relational row and virtual vector table)
Needs a Python whose sqlite3 can load extensions plus the packages sqlite-vec and numpy.
Output: stages_experiments/revision/stage3_write_path.json
"""
import os, sys, json, tempfile, sqlite3, importlib.util as ilu
import numpy as np
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
T = os.environ.get("THESIS_ROOT", os.path.join(REPO, "results", "reference"))
CODE = os.path.expanduser(os.environ.get("BSC_CV_ROOT", "~/code/bsc-cv"))
s = ilu.spec_from_file_location("detection_db", os.path.join(CODE, "src", "indexing", "detection_db.py"))
m = ilu.module_from_spec(s); sys.modules["detection_db"] = m; s.loader.exec_module(m)
vec = np.random.default_rng(42).standard_normal(384).astype("float32"); vec /= np.linalg.norm(vec); blob = vec.tobytes()
OBS = {"yolov8n fp32_640x480 (16 Jan, rep 0)": (112, 1.777344), "yolov8n fp32_640x480 (16 Jan, rep 4)": (99, 1.753906), "yolov8n fp32_1280x720 (16 Jan)": (33, 1.625),
       "fp32_1280x720 (17 Jan)": (11, 0.050781), "fp32_640x480 (17 Jan)": (35, 0.097656), "int8_640x480 (17 Jan)": (66, 0.156250),
       "int8_1280x720 (17 Jan)": (69, 0.164062), "control ondemand (18 Jan)": (270, 0.078125), "control performance (18 Jan)": (265, 0.078125)}
def size(n, cfg, batch):
    d = tempfile.mkdtemp(); p = os.path.join(d, "t.db")
    db = m.DetectionDatabase(p, create_indices=True, vector_dim=384 if cfg == "C" else None)
    if cfg == "C": assert db.has_vector_support, "sqlite-vec not loadable in this interpreter"
    recs = [m.DetectionRecord(timestamp=1.7686e9 + 0.2 * i, model_name="yolov8s", variant="int8", image_id=f"synthetic_{i}", class_id=0,
            class_name="person", confidence=0.5, bbox_x1=.1, bbox_y1=.1, bbox_x2=.9, bbox_y2=.9, embedding_blob=None if cfg == "A" else blob) for i in range(n)]
    for i in range(0, n, batch): db.insert_batch(recs[i:i + batch])
    out = db.get_db_size_mb(); db.close(); return out
res = {"sqlite": sqlite3.sqlite_version, "sqlite_vec_available": bool(m.SQLITE_VEC_AVAILABLE), "runs": {}}
for k, (n, o) in OBS.items():
    e = {c: round(size(n, c, 100), 6) for c in "ABC"}
    best = min(e, key=lambda c: abs(e[c] - o))
    res["runs"][k] = {"n_records": n, "logged_mb": o, "replayed_mb": e, "match": best, "abs_diff_kib": round(abs(e[best] - o) * 1024, 1)}
    print(k, res["runs"][k])
res["scaling_mib"] = {str(n): {c: round(size(n, c, 1000), 3) for c in "ABC"} for n in (104, 1000, 10000, 100000)}   # 104 = records in the query-latency DB
a, b_ = res["scaling_mib"]["10000"]["C"], res["scaling_mib"]["100000"]["C"]
res["bytes_per_record_C"] = round((b_ - a) * 2**20 / 90000, 1); res["bytes_per_record_B"] = round((res["scaling_mib"]["100000"]["B"] - res["scaling_mib"]["10000"]["B"]) * 2**20 / 90000, 1)
res["bytes_per_record_A"] = round((res["scaling_mib"]["100000"]["A"] - res["scaling_mib"]["10000"]["A"]) * 2**20 / 90000, 1)
res["extrapolated_1e6_gib_C"] = round((b_ + 900000 * res["bytes_per_record_C"] / 2**20) / 1024, 2)
print(json.dumps({k: res[k] for k in res if k != "runs"}, indent=0))
json.dump(res, open(os.path.join(T, "stages_experiments", "revision", "stage3_write_path.json"), "w"), indent=1)
