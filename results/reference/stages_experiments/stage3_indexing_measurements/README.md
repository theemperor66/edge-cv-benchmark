# Stage 3: Local Indexing & Semantic Search Measurements

## Overview
This directory contains raw performance data for **Research Question F3**:
> "To what extent can local indexing and semantic search be realized on edge hardware without unacceptably degrading real-time capability and resource consumption?"

We evaluate a **Class-based Embedding Strategy** where object class names (e.g., "person", "dog") are embedded using a lightweight text model (`BAAI/bge-small-en-v1.5`) and stored in a local SQLite vector database (`sqlite-vec`). This avoids running a heavy Vision Transformer (ViT) for every image crop while still enabling semantic queries (e.g., "canine" -> finds "dog").

These are the earlier measurements of Stage 3. The latencies and overheads reported in the thesis come from the controlled runs in `../pi_session_2026-12-22/` and `../pi_session_2026-12-22b/`; from this directory the thesis uses the analysis of the timing error, the governor control run, the threshold calibration and the off-device scaling.

## Measurement Files

### 1. `embedding_latency_pi.csv`
**Metric:** Latency (ms) of generating text embeddings on the Raspberry Pi 5 CPU.
- **Model:** `BAAI/bge-small-en-v1.5` (via `fastembed` + `ONNX Runtime`).
- **Hardware:** Raspberry Pi 5 (Cortex-A76).
- **Purpose:** Determines if on-device text embedding is fast enough for real-time user queries.
- **Key Result:** ~10 ms per text query.

### 2. `indexing_overhead_pi.csv`
**Metric:** Throughput (FPS) comparison between "Detection Only" and "Detection + Vector Indexing".
- **Baseline:** YOLOv8s (FP32/INT8) inference loop.
- **Experiment:** YOLOv8s inference + embedding lookup + `sqlite-vec` insertion.
- **Purpose:** Quantifies the performance penalty of maintaining a local vector index during active ingestion.
- **Key Result:** The apparent gain of +1.3 to +2.8 % throughput is a timing error: a monitoring thread extends the detection-only window by up to 0.5 s (`../revision/stage3_monitor_bias.json`, thesis Sec. 5.3.2). A control run under both governors shows no gain (`cpu_governor_test/`).

### 3. `query_latency_pi.csv`
**Metric:** End-to-end search latency (ms) for various query types.
- **Comparisons:**
  - Standard SQL filters (Time window, Class filter).
  - Vector KNN Search (k=10, k=50, 384-dim).
  - Hybrid Search (Vector KNN + SQL filter).
- **Purpose:** Verifies that vector search is responsive enough for interactive use (< 100ms).
- **Key Result:** Vector search (k=10) takes ~1.08 ms, which is comparable to standard SQL queries (~0.8 ms).

## Methodology Notes
- **Vector DB:** `sqlite-vec` v0.1.6 (compiled manually for aarch64).
- **Embedding Model:** `BAAI/bge-small-en-v1.5` (384 dimensions).
- **Platform:** Raspberry Pi 5, 8GB RAM, Python 3.11.
