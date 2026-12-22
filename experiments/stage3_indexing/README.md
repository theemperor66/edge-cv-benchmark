# Stage 3 — Indexing and search

A local, class-based semantic retrieval layer over the detection stream, backed
by SQLite with the `sqlite-vec` extension. The detection database and the query
benchmark live in `edgebench.indexing`.

| Script | Role |
|--------|------|
| `benchmark_sqlite_vec.py` | Insert and k-NN query performance of the vector store |
| `stage3_tau_eval.py` | Retrieval quality: calibrates the reject threshold and reports precision@k |

The indexing overhead reported in the thesis (0.4 % and 4.5 % throughput) comes from the
controlled runs in `experiments/revision/`; see `experiments/governor/` for the governor control run.
Environment: `requirements/device.txt` (Pi) or `requirements/base.txt` (host).
