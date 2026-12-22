#!/usr/bin/env python3
"""Pi-5 storage/query scaling of the Stage-3 prototype schema .

Replaces the *analytic projection* of Tab. 21 by measurements at n = 1e3, 1e4, 1e5 rows.
Run on the Raspberry Pi 5 inside the thesis
code tree (~/bsc-cv), with the governor pinned (performance, 2.4 GHz) as in Stage 2/3:

  cd ~/bsc-cv && python3 /path/to/pi_sqlite_scaling.py --code-root ~/bsc-cv --out results/pi_sqlite_scaling.csv

Exactly the prototype schema and query code are used: src.indexing.detection_db.DetectionDatabase
(detections table + 4 B-tree indices + sqlite-vec vec0 table, 384-d) and
src.indexing.query_benchmark.QueryBenchmark (50 runs per query type, mean/p95). Rows are synthetic but
schema-faithful: timestamps spread over 24 h, class drawn from the 80 COCO classes with a fixed seed (42),
embedding = the class's bge-small-en-v1.5 text vector (class regime, as in the prototype); falls back to
deterministic random unit vectors per class if fastembed is unavailable (logged).
Query types (as in Tab. 20): time window (5 min), class filter ('person'), combined (class + window),
vector k-NN k=10, vector k-NN k=50. File size is logged after a final commit (PRAGMA page_count*page_size).
"""
import argparse, csv, os, sys, time, datetime, random

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-root", default=os.path.expanduser("~/bsc-cv"))
    ap.add_argument("--sizes", default="1000,10000,100000")
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--workdir", default="/tmp/pi_sqlite_scaling")
    ap.add_argument("--out", default="pi_sqlite_scaling.csv")
    a = ap.parse_args()
    sys.path.insert(0, a.code_root)
    import importlib.util as ilu
    # load src.models.base without src.models.__init__ (which eagerly imports TensorFlow/LiteRT)
    spec = ilu.spec_from_loader("src.models", loader=None, is_package=True)
    pkg = ilu.module_from_spec(spec); pkg.__path__ = [os.path.join(a.code_root, "src", "models")]
    sys.modules["src.models"] = pkg
    import numpy as np
    from src.indexing.detection_db import DetectionDatabase, DetectionRecord, serialize_f32
    from src.indexing.query_benchmark import QueryBenchmark
    from src.models.base import COCO_CLASSES
    rng = random.Random(42); nrng = np.random.default_rng(42)
    try:
        from fastembed import TextEmbedding
        m = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
        vecs = np.array(list(m.embed(list(COCO_CLASSES))), dtype=np.float32); emb_src = "bge-small-en-v1.5"
    except Exception as e:
        vecs = nrng.standard_normal((len(COCO_CLASSES), 384)).astype(np.float32); emb_src = f"random (fastembed unavailable: {e})"
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    blobs = [serialize_f32(v.tolist()) for v in vecs]
    os.makedirs(a.workdir, exist_ok=True)
    gov = open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip() if os.path.exists("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") else "n/a"
    rows = []
    for n in [int(x) for x in a.sizes.split(",")]:
        path = os.path.join(a.workdir, f"scaling_{n}.db")
        if os.path.exists(path): os.remove(path)
        db = DetectionDatabase(path, create_indices=True, vector_dim=384)
        t_end = time.time(); t0 = t_end - 24 * 3600
        t_ins = time.perf_counter(); buf = []
        for i in range(n):
            c = rng.randrange(len(COCO_CLASSES))
            buf.append(DetectionRecord(timestamp=t0 + (t_end - t0) * i / n, model_name="yolov8s", variant="int8",
                                       image_id=f"syn_{i:07d}", class_id=c, class_name=COCO_CLASSES[c],
                                       confidence=0.25 + 0.75 * rng.random(), bbox_x1=0.1, bbox_y1=0.1,
                                       bbox_x2=0.6, bbox_y2=0.6, embedding_blob=blobs[c]))
            if len(buf) >= a.batch: db.insert_batch(buf); buf = []
        if buf: db.insert_batch(buf)
        ins_s = time.perf_counter() - t_ins
        db.conn.commit()
        pc = db.conn.execute("PRAGMA page_count").fetchone()[0]; ps = db.conn.execute("PRAGMA page_size").fetchone()[0]
        qb = QueryBenchmark(db, num_runs=a.runs)
        # window = last 5 min of the DATA: inserting takes longer than 5 min for large n, a window up to "now" would be empty
        win = lambda: 5.0 + (time.time() - t_end) / 60
        results = [qb.benchmark_time_window(win()), qb.benchmark_class_filter("person"),
                   qb.benchmark_combined(window_minutes=win()), qb.benchmark_vector_search(k=10), qb.benchmark_vector_search(k=50)]
        lat, cnt = qb._run_timed_query(lambda: db.query_by_class("person", limit=100))  # first page of 100 hits, newest first
        lim = dict(qb._compute_stats(lat, cnt), query_type="class_filter_limit100")
        for d in [r.to_dict() for r in results if r is not None] + [lim]:
            rows.append(dict(n_rows=n, query_type=d.get("query_type"), mean_ms=d.get("mean_latency_ms"),
                             p95_ms=d.get("p95_latency_ms"), median_ms=d.get("median_latency_ms"), max_ms=d.get("max_latency_ms"), hits=d.get("avg_result_count"), file_bytes=pc * ps, file_mib=pc * ps / 2**20,
                             insert_s=round(ins_s, 2), governor=gov, embeddings=emb_src,
                             kernel=os.uname().release, timestamp=datetime.datetime.now().isoformat()))
            print(n, rows[-1]["query_type"], f"{rows[-1]['mean_ms']:.3f} ms", f"{rows[-1]['file_mib']:.1f} MiB")
        db.conn.close()
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("wrote", a.out)

if __name__ == "__main__":
    main()
