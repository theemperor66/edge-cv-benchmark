"""
Experiment logging and result data structures.
"""

import csv
import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any
import numpy as np


@dataclass
class LatencyResult:
    """Result from latency measurement phase."""
    condition_id: str
    model_name: str
    variant: str
    resolution: str
    repetition: int
    
    # Timing metrics (all in milliseconds)
    mean_latency_ms: float
    median_latency_ms: float
    std_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    
    # Derived metrics
    theoretical_fps: float
    
    # System metrics
    cpu_percent_mean: float
    cpu_percent_max: float
    ram_used_mb: float
    ram_percent: float
    
    # Metadata
    num_inferences: int
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class EnergyResult:
    """Result from energy measurement phase."""
    condition_id: str
    model_name: str
    variant: str
    resolution: str
    repetition: int
    
    # Power metrics (all in Watts)
    p_base_w: float
    p_total_w: float
    p_compute_w: float
    
    # Inference metrics
    num_inferences: int
    measurement_duration_sec: float
    inference_rate: float  # inferences per second
    
    # Derived energy metrics
    energy_per_inference_j: float  # Joules per inference
    inferences_per_joule: float
    efficiency_inf_per_s_per_w: float  # inf/s/W
    
    # Metadata
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class AccuracyResult:
    """Result from accuracy evaluation phase."""
    condition_id: str
    model_name: str
    variant: str
    resolution: str
    
    # Detection metrics
    map_50: float  # mAP@0.5
    map_50_95: float  # mAP@[0.5:0.95]
    precision: float
    recall: float
    
    # Per-class metrics (optional)
    per_class_ap: Dict[str, float] = field(default_factory=dict)
    
    # Metadata
    num_images: int = 0
    num_detections: int = 0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class IndexingResult:
    """Result from indexing overhead measurement."""
    model_name: str
    variant: str
    resolution: str
    repetition: int
    
    # Detection-only metrics
    p_compute_det_only_w: float
    inference_rate_det_only: float
    energy_per_inf_det_only_j: float
    
    # Detection + indexing metrics
    p_compute_det_idx_w: float
    inference_rate_det_idx: float
    energy_per_inf_det_idx_j: float
    
    # Indexing overhead
    p_compute_idx_overhead_w: float
    energy_per_detection_idx_j: float
    
    # DB metrics
    num_detections_inserted: int
    db_size_mb: float
    
    # Insert performance
    inserts_per_sec: float
    
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class QueryResult:
    """Result from query benchmark."""
    query_type: str
    
    # Latency metrics (ms)
    mean_latency_ms: float
    median_latency_ms: float
    std_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    
    # Result counts
    avg_result_count: float
    
    # Metadata
    num_runs: int = 0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class EmbeddingBenchResult:
    """Result from text embedding benchmark."""
    model_name: str
    
    # Latency metrics (ms)
    mean_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    
    # Setup metrics
    model_load_sec: float
    
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class ExperimentLogger:
    """
    Centralized logging for all experiment results.
    Writes to both structured files (CSV/JSON) and human-readable logs.
    """
    
    def __init__(self, results_dir: str, logs_dir: str, experiment_name: str):
        self.results_dir = Path(results_dir)
        self.logs_dir = Path(logs_dir)
        self.experiment_name = experiment_name
        
        # Create directories
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        
        # Timestamp for this run
        self.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Setup logging
        self._setup_logging()
        
        # Initialize result files
        self._init_result_files()
    
    def _setup_logging(self):
        """Configure Python logging."""
        log_file = self.logs_dir / f"{self.experiment_name}_{self.run_timestamp}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(self.experiment_name)
        self.logger.info(f"Experiment started: {self.experiment_name}")
    
    def _init_result_files(self):
        """Initialize CSV files with headers."""
        # Latency results
        self.latency_file = self.results_dir / f"latency_{self.run_timestamp}.csv"
        self._write_csv_header(self.latency_file, [
            'condition_id', 'model_name', 'variant', 'resolution', 'repetition',
            'mean_latency_ms', 'median_latency_ms', 'std_latency_ms',
            'min_latency_ms', 'max_latency_ms', 'p95_latency_ms', 'p99_latency_ms',
            'theoretical_fps', 'cpu_percent_mean', 'cpu_percent_max',
            'ram_used_mb', 'ram_percent', 'num_inferences', 'timestamp'
        ])
        
        # Energy results
        self.energy_file = self.results_dir / f"energy_{self.run_timestamp}.csv"
        self._write_csv_header(self.energy_file, [
            'condition_id', 'model_name', 'variant', 'resolution', 'repetition',
            'p_base_w', 'p_total_w', 'p_compute_w',
            'num_inferences', 'measurement_duration_sec', 'inference_rate',
            'energy_per_inference_j', 'inferences_per_joule', 'efficiency_inf_per_s_per_w',
            'timestamp'
        ])
        
        # Accuracy results
        self.accuracy_file = self.results_dir / f"accuracy_{self.run_timestamp}.csv"
        self._write_csv_header(self.accuracy_file, [
            'condition_id', 'model_name', 'variant', 'resolution',
            'map_50', 'map_50_95', 'precision', 'recall',
            'num_images', 'num_detections', 'timestamp'
        ])
        
        # Indexing results
        self.indexing_file = self.results_dir / f"indexing_{self.run_timestamp}.csv"
        self._write_csv_header(self.indexing_file, [
            'model_name', 'variant', 'resolution', 'repetition',
            'p_compute_det_only_w', 'inference_rate_det_only', 'energy_per_inf_det_only_j',
            'p_compute_det_idx_w', 'inference_rate_det_idx', 'energy_per_inf_det_idx_j',
            'p_compute_idx_overhead_w', 'energy_per_detection_idx_j',
            'num_detections_inserted', 'db_size_mb', 'inserts_per_sec', 'timestamp'
        ])
        
        # Query results
        self.query_file = self.results_dir / f"queries_{self.run_timestamp}.csv"
        self._write_csv_header(self.query_file, [
            'query_type', 'mean_latency_ms', 'median_latency_ms', 'std_latency_ms',
            'min_latency_ms', 'max_latency_ms', 'p95_latency_ms', 'p99_latency_ms',
            'avg_result_count', 'num_runs', 'timestamp'
        ])
        
        # Power log (raw readings)
        self.power_log_file = self.results_dir / f"power_log_{self.run_timestamp}.csv"
        self._write_csv_header(self.power_log_file, [
            'timestamp', 'condition_id', 'phase', 'power_w', 'voltage_v', 'current_a'
        ])
        
        # Embedding benchmark results
        self.embedding_bench_file = self.results_dir / f"embedding_bench_{self.run_timestamp}.csv"
        self._write_csv_header(self.embedding_bench_file, [
            'model_name', 'mean_latency_ms', 'min_latency_ms', 'max_latency_ms',
            'model_load_sec', 'timestamp'
        ])
    
    def _write_csv_header(self, file_path: Path, headers: List[str]):
        """Write CSV header row."""
        with open(file_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
    
    def log_latency(self, result: LatencyResult):
        """Log latency measurement result."""
        self.logger.info(
            f"Latency: {result.condition_id} rep={result.repetition} "
            f"mean={result.mean_latency_ms:.2f}ms fps={result.theoretical_fps:.1f}"
        )
        self._append_csv(self.latency_file, asdict(result))
    
    def log_energy(self, result: EnergyResult):
        """Log energy measurement result."""
        self.logger.info(
            f"Energy: {result.condition_id} rep={result.repetition} "
            f"P_compute={result.p_compute_w:.2f}W E/inf={result.energy_per_inference_j:.4f}J"
        )
        self._append_csv(self.energy_file, asdict(result))
    
    def log_accuracy(self, result: AccuracyResult):
        """Log accuracy evaluation result."""
        self.logger.info(
            f"Accuracy: {result.condition_id} "
            f"mAP@0.5={result.map_50:.4f} mAP@[.5:.95]={result.map_50_95:.4f}"
        )
        # Write main result (without per_class_ap for CSV)
        data = asdict(result)
        data.pop('per_class_ap', None)
        self._append_csv(self.accuracy_file, data)
        
        # Save per-class AP to separate JSON
        if result.per_class_ap:
            json_path = self.results_dir / f"per_class_ap_{result.condition_id}.json"
            with open(json_path, 'w') as f:
                json.dump(result.per_class_ap, f, indent=2)
    
    def log_indexing(self, result: IndexingResult):
        """Log indexing overhead result."""
        self.logger.info(
            f"Indexing: {result.model_name}_{result.variant} "
            f"overhead={result.p_compute_idx_overhead_w:.3f}W "
            f"E/det_idx={result.energy_per_detection_idx_j:.6f}J"
        )
        self._append_csv(self.indexing_file, asdict(result))
    
    def log_query(self, result: QueryResult):
        """Log query benchmark result."""
        self.logger.info(
            f"Query: {result.query_type} "
            f"mean={result.mean_latency_ms:.2f}ms results={result.avg_result_count:.1f}"
        )
        self._append_csv(self.query_file, asdict(result))
    
    def log_embedding_bench(self, result: EmbeddingBenchResult):
        """Log embedding benchmark result."""
        self.logger.info(
            f"Embedding: {result.model_name} "
            f"mean={result.mean_latency_ms:.2f}ms load_time={result.model_load_sec:.2f}s"
        )
        self._append_csv(self.embedding_bench_file, asdict(result))
    
    def log_power_reading(self, condition_id: str, phase: str, 
                          power_w: float, voltage_v: float = 0.0, current_a: float = 0.0):
        """Log raw power meter reading."""
        data = {
            'timestamp': datetime.now().isoformat(),
            'condition_id': condition_id,
            'phase': phase,
            'power_w': power_w,
            'voltage_v': voltage_v,
            'current_a': current_a
        }
        self._append_csv(self.power_log_file, data)
    
    def _append_csv(self, file_path: Path, data: dict):
        """Append a row to CSV file."""
        with open(file_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=data.keys())
            writer.writerow(data)
    
    def log_baseline(self, p_base_w: float, duration_sec: float):
        """Log baseline power measurement."""
        self.logger.info(f"Baseline power: P_base={p_base_w:.3f}W (measured over {duration_sec:.0f}s)")
        
        # Save to dedicated file
        baseline_file = self.results_dir / f"baseline_{self.run_timestamp}.json"
        with open(baseline_file, 'w') as f:
            json.dump({
                'p_base_w': p_base_w,
                'duration_sec': duration_sec,
                'timestamp': datetime.now().isoformat()
            }, f, indent=2)
    
    def log_experiment_config(self, config: dict):
        """Save experiment configuration."""
        config_file = self.results_dir / f"config_{self.run_timestamp}.json"
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2, default=str)
        self.logger.info(f"Configuration saved to {config_file}")
    
    def info(self, message: str):
        """Log info message."""
        self.logger.info(message)
    
    def warning(self, message: str):
        """Log warning message."""
        self.logger.warning(message)
    
    def error(self, message: str):
        """Log error message."""
        self.logger.error(message)


def compute_latency_stats(times_ms: List[float]) -> Dict[str, float]:
    """Compute latency statistics from a list of timing measurements."""
    arr = np.array(times_ms)
    return {
        'mean_latency_ms': float(np.mean(arr)),
        'median_latency_ms': float(np.median(arr)),
        'std_latency_ms': float(np.std(arr)),
        'min_latency_ms': float(np.min(arr)),
        'max_latency_ms': float(np.max(arr)),
        'p95_latency_ms': float(np.percentile(arr, 95)),
        'p99_latency_ms': float(np.percentile(arr, 99)),
    }
