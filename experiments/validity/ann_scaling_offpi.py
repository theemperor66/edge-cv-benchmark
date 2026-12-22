#!/usr/bin/env python3
"""
ANN-Skalierung (illustrativ, OFF-PI).

Dieses synthetische Mikro-Benchmark illustriert den Uebergang ins "echte"
Indexierungsregime: exakte lineare Suche vs. HNSW (hnswlib) bei
n = 1k ... 1M Vektoren. Die exakte Suche ist ein vektorisierter
NumPy-Brute-Force-Scan und repraesentiert dasselbe O(n)-Regime, das
sqlite-vec (das Produktiv-Backend der Arbeit) ohne ANN-Index ausfuehrt --
die Skalierungsklasse ist identisch, die Absolutzeiten sind off-Pi.

WICHTIG: laeuft auf der Entwicklungsmaschine, NICHT auf dem Raspberry Pi.
Absolutzeiten sind daher NICHT mit den Pi-Stufe-3-Werten vergleichbar; nur die
SKALIERUNGSFORM (O(n) exakt vs. ~O(log n) ANN) und der Recall-Verlust sind
aussagekraeftig. Dim = 384 (bge-small-en-v1.5, wie in Stufe 3). Seeds fix.
"""
import os, sys, json, time, csv, sqlite3, argparse, statistics, datetime
import numpy as np

DIM = 384                      # bge-small-en-v1.5 (wie Stufe 3)
NS = [1000, 10000, 100000, 1000000]
NQ = 200                       # Abfragen
K = 10
HNSW_M = 16
HNSW_EFC = 200
HNSW_EF = 128
SEED = 42
OUT_DIR = "results/stage3"

def log(*a): print(f"[{datetime.datetime.now():%H:%M:%S}]", *a, flush=True)

def _normit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

def gen(n, d, seed, centers=None):
    """Synthetische *geclusterte* Embeddings (Mischung von Gausskeulen auf der
    Einheitssphaere). Reine Gauss-Zufallsvektoren waeren in 384-D nahezu
    aequidistant (Fluch der Dimensionalitaet) und nicht repraesentativ fuer
    semantische Embeddings; geclusterte Daten bilden die reale ANN-Charakteristik
    (hoher Recall bei grossem Speedup) ab."""
    rng = np.random.default_rng(seed)
    if centers is None:
        nc = int(max(16, min(4096, n // 40)))
        centers = _normit(rng.standard_normal((nc, d)).astype("float32"))
    nc = centers.shape[0]
    assign = rng.integers(0, nc, size=n)
    x = centers[assign] + 0.12 * rng.standard_normal((n, d)).astype("float32")
    return _normit(x.astype("float32")), centers

def exact_build_query(data, queries, k):
    """Exakte lineare Suche (vektorisierter NumPy-Brute-Force, Kosinus via
    normalisierte Inner-Products). Repraesentiert das O(n)-Regime von
    sqlite-vec ohne ANN-Index; 'build' = einmalige Float32-Matrix im RAM."""
    n, d = data.shape
    t0 = time.perf_counter()
    base = np.ascontiguousarray(data, dtype="float32")  # vectors already L2-normed
    build_s = time.perf_counter() - t0
    res, lat = [], []
    for q in queries:
        t0 = time.perf_counter()
        sims = base @ q                       # (n,) cosine sims (unit vectors)
        idx = np.argpartition(-sims, k)[:k]
        idx = idx[np.argsort(-sims[idx])]
        lat.append((time.perf_counter() - t0) * 1000.0)
        res.append([int(i) for i in idx])
    return build_s, statistics.median(lat), float(np.percentile(lat, 95)), res

def hnsw_build_query(data, queries, k):
    import hnswlib
    n, d = data.shape
    p = hnswlib.Index(space="cosine", dim=d)
    p.init_index(max_elements=n, ef_construction=HNSW_EFC, M=HNSW_M)
    t0 = time.perf_counter()
    p.add_items(data, np.arange(n))
    build_s = time.perf_counter() - t0
    p.set_ef(HNSW_EF)
    lat, res = [], []
    for q in queries:
        t0 = time.perf_counter()
        lbl, _ = p.knn_query(q, k=k)
        lat.append((time.perf_counter() - t0) * 1000.0)
        res.append(list(lbl[0]))
    return build_s, statistics.median(lat), float(np.percentile(lat, 95)), res

def recall_at_k(approx, exact, k):
    tot = 0.0
    for a, e in zip(approx, exact):
        tot += len(set(a[:k]) & set(e[:k])) / float(k)
    return tot / len(approx)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="only n=1000,10000")
    ap.add_argument("--max-n", type=int, default=None)
    args = ap.parse_args()
    ns = [1000, 10000] if args.smoke else NS
    if args.max_n: ns = [n for n in ns if n <= args.max_n]

    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    q_seed_base = 99
    for n in ns:
        log(f"=== n={n} (dim={DIM}) ===")
        data, centers = gen(n, DIM, SEED + n)
        queries, _ = gen(NQ, DIM, q_seed_base, centers=centers)
        log("  exakt (NumPy linear scan) ...")
        sb, smed, sp95, sres = exact_build_query(data, queries, K)
        log(f"    build={sb:.2f}s  query med={smed:.3f}ms  p95={sp95:.3f}ms")
        log("  hnswlib (ANN) ...")
        hb, hmed, hp95, hres = hnsw_build_query(data, queries, K)
        rec = recall_at_k(hres, sres, K)  # ground truth = exact (sqlite-vec)
        log(f"    build={hb:.2f}s  query med={hmed:.3f}ms  p95={hp95:.3f}ms  recall@{K}={rec:.4f}")
        rows.append(dict(n=n, dim=DIM, nq=NQ, k=K,
                         exact_build_s=round(sb, 4), exact_query_ms_med=round(smed, 4),
                         exact_query_ms_p95=round(sp95, 4),
                         hnsw_build_s=round(hb, 4), hnsw_query_ms_med=round(hmed, 4),
                         hnsw_query_ms_p95=round(hp95, 4),
                         hnsw_recall_at_k=round(rec, 4),
                         hnsw_M=HNSW_M, hnsw_efc=HNSW_EFC, hnsw_ef=HNSW_EF,
                         machine="dev (off-Pi)", seed=SEED,
                         timestamp=datetime.datetime.now().isoformat()))
        # write incrementally so a long 1M step never loses earlier rows
        csv_p = os.path.join(OUT_DIR, "scaling_offpi.csv")
        with open(csv_p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        json.dump(rows, open(os.path.join(OUT_DIR, "scaling_offpi.json"), "w"), indent=2)
    log(f"DONE -> {OUT_DIR}/scaling_offpi.csv")
    for r in rows:
        log(f"  n={r['n']:>8} exact_med={r['exact_query_ms_med']:.3f}ms "
            f"hnsw_med={r['hnsw_query_ms_med']:.3f}ms recall@{K}={r['hnsw_recall_at_k']:.3f} "
            f"exact_build={r['exact_build_s']:.1f}s hnsw_build={r['hnsw_build_s']:.1f}s")

if __name__ == "__main__":
    main()
