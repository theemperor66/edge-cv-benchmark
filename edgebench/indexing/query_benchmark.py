"""
Query performance benchmarking for the detection database.
"""

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Callable, Any, Optional
import numpy as np

from .detection_db import DetectionDatabase, serialize_f32


@dataclass
class QueryResult:
    """Result from query benchmark."""
    query_type: str
    query_description: str
    
    # Latency metrics (milliseconds)
    mean_latency_ms: float
    median_latency_ms: float
    std_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    
    # Result info
    avg_result_count: float
    total_runs: int
    
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> dict:
        """Convert to dictionary for logging."""
        return {
            'query_type': self.query_type,
            'query_description': self.query_description,
            'mean_latency_ms': self.mean_latency_ms,
            'median_latency_ms': self.median_latency_ms,
            'std_latency_ms': self.std_latency_ms,
            'min_latency_ms': self.min_latency_ms,
            'max_latency_ms': self.max_latency_ms,
            'p95_latency_ms': self.p95_latency_ms,
            'p99_latency_ms': self.p99_latency_ms,
            'avg_result_count': self.avg_result_count,
            'total_runs': self.total_runs,
            'timestamp': self.timestamp,
        }


class QueryBenchmark:
    """
    Benchmark query performance on the detection database.
    """
    
    def __init__(self, db: DetectionDatabase, num_runs: int = 50):
        """
        Initialize benchmark.
        
        Args:
            db: DetectionDatabase instance.
            num_runs: Number of times to run each query for timing.
        """
        self.db = db
        self.num_runs = num_runs
        self.results: List[QueryResult] = []
    
    def _run_timed_query(
        self,
        query_func: Callable[[], Any],
        num_runs: Optional[int] = None
    ) -> tuple:
        """
        Run a query multiple times and collect timing data.
        
        Returns:
            (latency_list_ms, result_counts)
        """
        if num_runs is None:
            num_runs = self.num_runs
        
        latencies = []
        result_counts = []
        
        for _ in range(num_runs):
            t0 = time.perf_counter()
            results = query_func()
            t1 = time.perf_counter()
            
            latencies.append((t1 - t0) * 1000)  # Convert to ms
            result_counts.append(len(results) if hasattr(results, '__len__') else 0)
        
        return latencies, result_counts
    
    def _compute_stats(
        self,
        latencies: List[float],
        result_counts: List[int]
    ) -> dict:
        """Compute statistics from timing data."""
        arr = np.array(latencies)
        return {
            'mean_latency_ms': float(np.mean(arr)),
            'median_latency_ms': float(np.median(arr)),
            'std_latency_ms': float(np.std(arr)),
            'min_latency_ms': float(np.min(arr)),
            'max_latency_ms': float(np.max(arr)),
            'p95_latency_ms': float(np.percentile(arr, 95)),
            'p99_latency_ms': float(np.percentile(arr, 99)),
            'avg_result_count': float(np.mean(result_counts)),
            'total_runs': len(latencies),
        }
    
    def benchmark_time_window(self, window_minutes: float = 5.0) -> QueryResult:
        """
        Benchmark: Query all detections in the last N minutes.
        """
        cutoff = time.time() - (window_minutes * 60)
        end_time = time.time()
        
        def query():
            return self.db.query_by_time_window(cutoff, end_time)
        
        latencies, counts = self._run_timed_query(query)
        stats = self._compute_stats(latencies, counts)
        
        result = QueryResult(
            query_type='time_window',
            query_description=f'All detections in last {window_minutes} minutes',
            **stats
        )
        self.results.append(result)
        return result
    
    def benchmark_class_filter(self, class_name: str = 'person') -> QueryResult:
        """
        Benchmark: Query all detections of a specific class.
        """
        def query():
            return self.db.query_by_class(class_name)
        
        latencies, counts = self._run_timed_query(query)
        stats = self._compute_stats(latencies, counts)
        
        result = QueryResult(
            query_type='class_filter',
            query_description=f'All detections of class "{class_name}"',
            **stats
        )
        self.results.append(result)
        return result
    
    def benchmark_combined(
        self,
        class_name: str = 'person',
        window_minutes: float = 5.0
    ) -> QueryResult:
        """
        Benchmark: Query by class AND time window.
        """
        cutoff = time.time() - (window_minutes * 60)
        end_time = time.time()
        
        def query():
            return self.db.query_combined(class_name, cutoff, end_time)
        
        latencies, counts = self._run_timed_query(query)
        stats = self._compute_stats(latencies, counts)
        
        result = QueryResult(
            query_type='combined',
            query_description=f'Class "{class_name}" in last {window_minutes} min',
            **stats
        )
        self.results.append(result)
        return result
    
    def benchmark_recent(self, minutes: float = 5.0) -> QueryResult:
        """
        Benchmark: Query recent detections using optimized method.
        """
        def query():
            return self.db.query_recent(minutes=minutes)
        
        latencies, counts = self._run_timed_query(query)
        stats = self._compute_stats(latencies, counts)
        
        result = QueryResult(
            query_type='recent',
            query_description=f'Recent detections (last {minutes} min)',
            **stats
        )
        self.results.append(result)
        return result
    
    def benchmark_count(self) -> QueryResult:
        """
        Benchmark: Count total detections.
        """
        def query():
            return [self.db.count_all()]
        
        latencies, counts = self._run_timed_query(query)
        stats = self._compute_stats(latencies, counts)
        
        result = QueryResult(
            query_type='count_all',
            query_description='Count total detections',
            **stats
        )
        self.results.append(result)
        return result
    
    def benchmark_count_by_class(self) -> QueryResult:
        """
        Benchmark: Count detections grouped by class.
        """
        def query():
            counts = self.db.count_by_class()
            return list(counts.items())
        
        latencies, counts = self._run_timed_query(query)
        stats = self._compute_stats(latencies, counts)
        
        result = QueryResult(
            query_type='count_by_class',
            query_description='Count by class (aggregation)',
            **stats
        )
        self.results.append(result)
        return result
        
    def benchmark_vector_search(self, k: int = 10, class_filter: Optional[str] = None) -> QueryResult:
        """
        Benchmark: Vector similarity search (KNN).
        """
        if not self.db.has_vector_support or not self.db.vector_dim:
            print("Skipping vector search benchmark (not enabled in DB)")
            return None

        # Pre-generate random query vectors
        rng = np.random.default_rng(42)
        query_vectors = []
        for _ in range(self.num_runs):
            # Generate random vector
            vec = rng.random(self.db.vector_dim, dtype=np.float32)
            # Normalize to unit length (L2 norm)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            query_vectors.append(serialize_f32(vec.tolist()))
        
        # We need a custom runner here because the query arg changes (different random vector each time)
        latencies = []
        result_counts = []
        
        for q_vec in query_vectors:
            t0 = time.perf_counter()
            results = self.db.query_similar(q_vec, k=k, class_name=class_filter)
            t1 = time.perf_counter()
            
            latencies.append((t1 - t0) * 1000)
            result_counts.append(len(results))
            
        stats = self._compute_stats(latencies, result_counts)
        
        desc = f"Vector KNN (k={k})"
        type_name = f"vector_knn_k{k}"
        if class_filter:
            desc += f" + Class '{class_filter}'"
            type_name += f"_filter_{class_filter}"
            
        result = QueryResult(
            query_type=type_name,
            query_description=desc,
            **stats
        )
        self.results.append(result)
        return result
    
    def run_all_benchmarks(self) -> List[QueryResult]:
        """
        Run all standard query benchmarks.
        
        Returns:
            List of QueryResult objects.
        """
        self.results = []
        
        print("Running query benchmarks...")
        print(f"  Database size: {self.db.count_all()} records")
        
        print("  - Time window query...")
        self.benchmark_time_window()
        
        print("  - Class filter query...")
        self.benchmark_class_filter()
        
        print("  - Combined query...")
        self.benchmark_combined()
        
        print("  - Recent detections...")
        self.benchmark_recent()
        
        print("  - Count all...")
        self.benchmark_count()
        
        print("  - Count by class...")
        self.benchmark_count_by_class()
        
        if self.db.has_vector_support:
            print("  - Vector search (k=10)...")
            self.benchmark_vector_search(k=10)
            
            print("  - Vector search (k=50)...")
            self.benchmark_vector_search(k=50)
            
            print("  - Vector search (k=10 + class filter)...")
            self.benchmark_vector_search(k=10, class_filter='person')
        
        print(f"Completed {len(self.results)} benchmarks.")
        return self.results
    
    def print_summary(self) -> None:
        """Print a summary table of all results."""
        if not self.results:
            print("No benchmark results available.")
            return
        
        print("\n" + "=" * 80)
        print("QUERY BENCHMARK RESULTS")
        print("=" * 80)
        print(f"{'Query Type':<20} {'Mean (ms)':<12} {'Median (ms)':<12} {'P95 (ms)':<12} {'Avg Results':<12}")
        print("-" * 80)
        
        for r in self.results:
            print(f"{r.query_type:<20} {r.mean_latency_ms:<12.3f} {r.median_latency_ms:<12.3f} "
                  f"{r.p95_latency_ms:<12.3f} {r.avg_result_count:<12.1f}")
        
        print("=" * 80)
