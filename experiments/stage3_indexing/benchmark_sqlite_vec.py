#!/usr/bin/env python3
"""
Benchmark script for sqlite-vec on Raspberry Pi / macOS.
Requires: pip install sqlite-vec numpy

This script evaluates:
1. Insert performance (vectors + metadata)
2. Vector Search performance (KNN)
3. Disk usage
"""

import sqlite3
import time
import struct
import random
import os
import argparse
import numpy as np
from pathlib import Path
import sqlite_vec

# Try to import pysqlite3 as sqlite3, otherwise fallback to standard sqlite3
try:
    import pysqlite3 as sqlite3
except ImportError:
    import sqlite3

import time
import struct

def serialize_f32(vector: list[float]) -> bytes:
    """Serializes a list of floats into a raw bytes object (little-endian)."""
    return struct.pack(f'{len(vector)}f', *vector)

class VectorBenchmark:
    def __init__(self, db_path="benchmark_vec.db", dim=256):
        self.db_path = db_path
        self.dim = dim
        self.conn = None
        
    def setup(self):
        """Initialize database with sqlite-vec extension."""
        if os.path.exists(self.db_path):
            os.remove(self.db_path)
            
        self.conn = sqlite3.connect(self.db_path)
        self.conn.enable_load_extension(True)
        sqlite_vec.load(self.conn)
        self.conn.enable_load_extension(False)
        
        cursor = self.conn.cursor()
        
        # Check version
        cursor.execute("SELECT vec_version()")
        print(f"sqlite-vec version: {cursor.fetchone()[0]}")
        
        # Create table with vector support
        # We use a virtual table 'vec0' for vector search
        # And a standard table for metadata (simulating detection_db)
        
        # 1. Standard metadata table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL,
                class_id INTEGER,
                confidence REAL
            )
        """)
        
        # 2. Vector table (using vec0)
        # We link them via rowid (assuming 1:1 mapping for simplicity in this benchmark)
        cursor.execute(f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS vec_items USING vec0(
                embedding float[{self.dim}]
            )
        """)
        
        self.conn.commit()

    def generate_data(self, count):
        """Generate random vectors and metadata."""
        print(f"Generating {count} synthetic records (dim={self.dim})...")
        vectors = np.random.rand(count, self.dim).astype(np.float32)
        metadata = []
        for i in range(count):
            metadata.append((
                time.time(),
                random.randint(0, 80), # class_id
                random.uniform(0.5, 1.0) # confidence
            ))
        return vectors, metadata

    def benchmark_insert(self, vectors, metadata):
        """Benchmark insertion speed."""
        print("\n--- Benchmarking Insert ---")
        start_time = time.time()
        
        cursor = self.conn.cursor()
        
        # Insert metadata
        cursor.executemany(
            "INSERT INTO detections (timestamp, class_id, confidence) VALUES (?, ?, ?)",
            metadata
        )
        
        # Insert vectors
        # Note: sqlite-vec expects raw bytes or specific format depending on binding.
        # The python wrapper might handle serialization if using the right helper, 
        # but pure SQL insert into vec0 expects raw bytes for float array?
        # Let's use struct.pack for safety as per common sqlite vector ext patterns or the library helper.
        # sqlite-vec python bindings might allow passing list/bytes directly.
        # We will try passing bytes.
        
        vec_data = [(serialize_f32(v.tolist()),) for v in vectors]
        
        cursor.executemany(
            "INSERT INTO vec_items(embedding) VALUES (?)",
            vec_data
        )
        
        self.conn.commit()
        end_time = time.time()
        
        duration = end_time - start_time
        count = len(vectors)
        print(f"Inserted {count} records in {duration:.4f}s")
        print(f"Throughput: {count/duration:.2f} inserts/sec")
        
        # Check DB size
        size_mb = os.path.getsize(self.db_path) / (1024 * 1024)
        print(f"Database size: {size_mb:.2f} MB")

    def benchmark_search(self, query_vectors, k=10):
        """Benchmark K-Nearest Neighbors search."""
        print(f"\n--- Benchmarking Search (Top-{k}) ---")
        
        cursor = self.conn.cursor()
        times = []
        
        for v in query_vectors:
            q_bytes = serialize_f32(v.tolist())
            
            t0 = time.time()
            cursor.execute(f"""
                SELECT
                    rowid,
                    distance
                FROM vec_items
                WHERE embedding MATCH ?
                ORDER BY distance
                LIMIT {k}
            """, (q_bytes,))
            results = cursor.fetchall()
            t1 = time.time()
            times.append((t1 - t0) * 1000) # ms
            
        avg_time = sum(times) / len(times)
        p95 = np.percentile(times, 95)
        p99 = np.percentile(times, 99)
        
        print(f"Avg Latency: {avg_time:.4f} ms")
        print(f"P95 Latency: {p95:.4f} ms")
        print(f"P99 Latency: {p99:.4f} ms")
        print(f"QPS: {1000/avg_time:.2f}")

    def close(self):
        if self.conn:
            self.conn.close()

def main():
    parser = argparse.ArgumentParser(description="Benchmark sqlite-vec")
    parser.add_argument("--count", type=int, default=10000, help="Number of records")
    parser.add_argument("--dim", type=int, default=256, help="Vector dimension")
    parser.add_argument("--queries", type=int, default=100, help="Number of queries")
    args = parser.parse_args()

    bench = VectorBenchmark(dim=args.dim)
    
    try:
        bench.setup()
        
        # Prepare Data
        train_vecs, train_meta = bench.generate_data(args.count)
        query_vecs, _ = bench.generate_data(args.queries)
        
        # Run Benchmarks
        bench.benchmark_insert(train_vecs, train_meta)
        bench.benchmark_search(query_vecs)
        
    finally:
        bench.close()
        # Cleanup
        # if os.path.exists(bench.db_path):
        #     os.remove(bench.db_path)

if __name__ == "__main__":
    main()
