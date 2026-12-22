#!/usr/bin/env python3
"""Integrated prototype (plan step B3): the design of chapter 4 as one running pipeline.
  detector loop -> bounded queue -> writer thread (batched transactions, WAL) -> normalised SQLite schema (one vector per class)
  query thread: text -> embedding -> reject rule max cos >= tau -> class id -> index on (class_id, timestamp) -> newest hits, while detection runs
Modes: detect | sync | async | async+query.  Detector: --detector stub (busy loop of --stub-ms, off-Pi correctness test) or a LiteRT file with --images.
Every run writes one JSON file: frames, records, queue depth, waits of the detector loop, write and query latencies, checks. Timings off the Pi are NOT results of the thesis.
"""
import argparse, json, os, queue, random, sqlite3, threading, time, numpy as np
TAU, DIM = 0.75, 384
SCHEMA = ["CREATE TABLE classes(class_id INTEGER PRIMARY KEY, name TEXT NOT NULL, embedding BLOB NOT NULL)",
          "CREATE TABLE detections(id INTEGER PRIMARY KEY, timestamp REAL NOT NULL, source TEXT NOT NULL, class_id INTEGER NOT NULL REFERENCES classes(class_id), confidence REAL NOT NULL, x1 REAL, y1 REAL, x2 REAL, y2 REAL)",
          "CREATE INDEX idx_class_time ON detections(class_id, timestamp)", "CREATE INDEX idx_time ON detections(timestamp)"]
INS = "INSERT INTO detections(timestamp, source, class_id, confidence, x1, y1, x2, y2) VALUES (?,?,?,?,?,?,?,?)"

class Embedder:
    def __init__(self):
        from fastembed import TextEmbedding
        self.m = TextEmbedding("BAAI/bge-small-en-v1.5"); list(self.m.embed(["warm up"]))
    def __call__(self, texts):
        v = np.array(list(self.m.embed(list(texts))), np.float32); return v / np.linalg.norm(v, axis=1, keepdims=True)

def connect(p):
    c = sqlite3.connect(p, check_same_thread=False, timeout=30); c.execute("PRAGMA journal_mode=WAL"); c.execute("PRAGMA synchronous=NORMAL"); return c

class Writer(threading.Thread):
    """Takes frames from the bounded queue, one transaction per batch. A full queue blocks the detector loop (no silent loss); the wait is measured."""
    def __init__(self, path, q, batch): super().__init__(); self.path, self.q, self.batch, self.t, self.n, self.err = path, q, batch, [], 0, None
    def run(self):
        try:
            c = connect(self.path); stop = False
            while not stop:
                rows = []; item = self.q.get()
                while item is not None:
                    rows += item
                    if len(rows) >= self.batch: break
                    try: item = self.q.get_nowait()
                    except queue.Empty: break
                stop = item is None
                if rows:
                    t0 = time.perf_counter()
                    with c: c.executemany(INS, rows)
                    self.t.append(((time.perf_counter() - t0) * 1e3, len(rows))); self.n += len(rows)
            c.close()
        except Exception as e: self.err = repr(e)

class Search:
    def __init__(self, path, emb): self.c = connect(path); r = self.c.execute("SELECT class_id, name, embedding FROM classes ORDER BY class_id").fetchall(); self.ids = [x[0] for x in r]; self.names = [x[1] for x in r]; self.E = np.stack([np.frombuffer(x[2], np.float32) for x in r]); self.emb = emb
    def __call__(self, text, limit=100, t_from=None, t_to=None):
        t0 = time.perf_counter(); s = self.E @ self.emb([text])[0]; k = int(s.argmax()); t1 = time.perf_counter()
        if s[k] < TAU: return dict(query=text, accepted=False, score=float(s[k]), nearest=self.names[k], hits=[], embed_ms=(t1 - t0) * 1e3, db_ms=0.0)
        w, a = "class_id=?", [self.ids[k]]
        if t_from is not None: w += " AND timestamp>=?"; a.append(t_from)
        if t_to is not None: w += " AND timestamp<=?"; a.append(t_to)
        h = self.c.execute(f"SELECT id, timestamp, class_id FROM detections WHERE {w} ORDER BY timestamp DESC LIMIT ?", a + [limit]).fetchall()
        return dict(query=text, accepted=True, score=float(s[k]), nearest=self.names[k], hits=h, embed_ms=(t1 - t0) * 1e3, db_ms=(time.perf_counter() - t1) * 1e3)

def stub(ms, mean, rng):
    def f(i):
        t = time.perf_counter()
        while (time.perf_counter() - t) * 1e3 < ms: pass
        return [(int(rng.integers(80)), float(rng.random()), *map(float, rng.random(4) * 640)) for _ in range(rng.poisson(mean))]
    return f

def litert(path, images, threads):
    """Same detector class as in the measurements of stage 2 and 3 (score threshold 0.25, NMS-IoU 0.45), with the correction for files with two outputs."""
    import glob, sys, cv2
    sys.path[:0] = [os.path.expanduser(os.environ.get("BSC_CV_ROOT", "~/bsc-cv")), os.path.dirname(os.path.abspath(__file__))]
    import pi_worker_fixed as W; from edgebench.models.litert import LiteRTDetector
    W._two_output_fix(); d = LiteRTDetector("proto", "int8", 0.25, 0.45, num_threads=threads); d.load(path); ims = [cv2.imread(p) for p in sorted(glob.glob(images))]; assert ims, "no images"
    return lambda i: [(int(x.class_id), float(x.confidence), *map(float, x.bbox)) for x in d.predict(ims[i % len(ims)])]

def main():
    a = argparse.ArgumentParser(); a.add_argument("--mode", choices=["detect", "sync", "async", "async+query"], required=True); a.add_argument("--db", required=True); a.add_argument("--out", required=True); a.add_argument("--labels", required=True)
    a.add_argument("--duration", type=float, default=40); a.add_argument("--detector", default="stub"); a.add_argument("--images", default=""); a.add_argument("--stub-ms", type=float, default=20); a.add_argument("--mean", type=float, default=5.3); a.add_argument("--threads", type=int, default=4)
    a.add_argument("--queue", type=int, default=32); a.add_argument("--batch", type=int, default=50); a.add_argument("--qps", type=float, default=1.0); a.add_argument("--prefill", type=int, default=0); a = a.parse_args()
    names = json.load(open(a.labels)); emb = Embedder(); [os.remove(a.db + s) for s in ("", "-wal", "-shm") if os.path.exists(a.db + s)]
    c = connect(a.db); [c.execute(s) for s in SCHEMA]; rng = np.random.default_rng(42)
    with c:
        c.executemany("INSERT INTO classes VALUES (?,?,?)", [(i, n, e.tobytes()) for i, (n, e) in enumerate(zip(names, emb(names)))]); t = time.time()
        if a.prefill: c.executemany(INS, ((t - a.prefill + i, "prefill", int(k), 0.5, 0., 0., 1., 1.) for i, k in enumerate(rng.integers(0, 80, a.prefill))))
    det = stub(a.stub_ms, a.mean, rng) if a.detector == "stub" else litert(a.detector, a.images, a.threads); [det(i) for i in range(5)]
    q = queue.Queue(maxsize=a.queue); w = Writer(a.db, q, a.batch) if a.mode.startswith("async") else None; done = threading.Event(); Q, sent, wait, depth, tw, frames, sync_n = [], 0, [], [], [], 0, 0
    def asker():
        s = Search(a.db, emb); r = random.Random(42); texts = names + ["automobile", "tv set", "quantum physics", "tax return"]
        while not done.wait(1 / a.qps): Q.append(s(r.choice(texts)))
    if w: w.start()
    th = threading.Thread(target=asker) if a.mode == "async+query" else None; th and th.start(); t0u = time.time(); t0 = time.perf_counter()
    while time.perf_counter() - t0 < a.duration:
        d = det(frames); now = time.time(); frames += 1; rows = [(now, f"frame{frames}", *x) for x in d]
        if a.mode == "sync" and rows:
            t1 = time.perf_counter()
            with c: c.executemany(INS, rows)
            tw.append((time.perf_counter() - t1) * 1e3); sync_n += len(rows)
        elif w and rows: t1 = time.perf_counter(); q.put(rows); wait.append((time.perf_counter() - t1) * 1e3); depth.append(q.qsize()); sent += len(rows)
    T = time.perf_counter() - t0; t1u = time.time(); done.set(); th and th.join()
    if w: q.put(None); w.join()
    n = c.execute("SELECT count(*) FROM detections WHERE source<>'prefill'").fetchone()[0]; st = lambda x: None if not len(x) else dict(n=len(x), mean=float(np.mean(x)), p50=float(np.median(x)), p95=float(np.percentile(x, 95)), max=float(np.max(x)))
    s = Search(a.db, emb); bad = 0; allr = c.execute("SELECT id, timestamp, class_id FROM detections").fetchall()
    for nm in names:                                                     # every class: hits must equal a brute-force filter
        r = s(nm); exp = sorted((x for x in allr if x[2] == names.index(nm)), key=lambda x: -x[1])[:100]; bad += not (r["accepted"] and r["nearest"] == nm and [x[1] for x in r["hits"]] == [x[1] for x in exp])
    out = dict(args=vars(a), t0_unix=t0u, t1_unix=t1u, seconds=T, frames=frames, fps=frames / T, records_expected=(sent if w else sync_n), records_stored=n, writer_error=w.err if w else None, queue_wait_ms=st(wait), queue_depth=st(depth), sync_write_ms=st(tw), writer_batch_ms=st([x[0] for x in w.t]) if w else None,
               query_total_ms=st([x["embed_ms"] + x["db_ms"] for x in Q]), query_db_ms=st([x["db_ms"] for x in Q if x["accepted"]]), queries=len(Q), rejected=sum(not x["accepted"] for x in Q), class_queries_wrong=bad,
               reject_examples=[{k: v for k, v in s(t).items() if k != "hits"} for t in ("automobile", "quantum physics", "tax return")], db_bytes=os.path.getsize(a.db))
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps({k: out[k] for k in ("fps", "frames", "records_expected", "records_stored", "class_queries_wrong", "queries", "rejected", "writer_error")}))
    if a.mode != "detect": assert n == out["records_expected"], "records lost"
if __name__ == "__main__": main()
