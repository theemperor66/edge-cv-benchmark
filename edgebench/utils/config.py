"""
Configuration loader and utilities.
"""

import os
import yaml
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from pathlib import Path


@dataclass
class Resolution:
    name: str
    width: int
    height: int


@dataclass
class ModelVariant:
    name: str
    quantization: Optional[str] = None


@dataclass
class ModelConfig:
    family: str
    framework: str
    weights: str
    variants: List[ModelVariant] = field(default_factory=list)


@dataclass
class ExperimentConfig:
    """Main experiment configuration."""
    
    # Hardware
    device: str = "raspberry_pi_5"
    ram_gb: int = 8
    power_meter: str = "JT-TC66C"
    
    # Experiment params
    name: str = "edge_detection_benchmark"
    repetitions: int = 3
    warmup_iterations: int = 50
    measurement_duration_sec: int = 180
    baseline_measurement_sec: int = 180
    
    # Models and resolutions
    models: Dict[str, ModelConfig] = field(default_factory=dict)
    resolutions: List[Resolution] = field(default_factory=list)
    
    # Dataset
    dataset_root: str = "./data/coco"
    annotation_file: str = "annotations/instances_val2017.json"
    images_dir: str = "val2017"
    num_eval_images: int = 2000
    num_latency_images: int = 200
    
    # Indexing
    db_path: str = "./results/detections.db"
    batch_size: int = 1000
    num_synthetic_detections: int = 50000
    
    # Query benchmark
    query_repetitions: int = 50
    
    # Output paths
    results_dir: str = "./results"
    logs_dir: str = "./logs"
    plots_dir: str = "./plots"
    
    # Power sampling
    power_sample_rate_hz: float = 2.0


def load_config(config_path: str = "config/experiment_config.yaml") -> ExperimentConfig:
    """Load configuration from YAML file."""
    
    with open(config_path, 'r') as f:
        raw = yaml.safe_load(f)
    
    config = ExperimentConfig()
    
    # Hardware
    hw = raw.get('hardware', {})
    config.device = hw.get('device', config.device)
    config.ram_gb = hw.get('ram_gb', config.ram_gb)
    config.power_meter = hw.get('power_meter', config.power_meter)
    
    # Experiment
    exp = raw.get('experiment', {})
    config.name = exp.get('name', config.name)
    config.repetitions = exp.get('repetitions', config.repetitions)
    config.warmup_iterations = exp.get('warmup_iterations', config.warmup_iterations)
    config.measurement_duration_sec = exp.get('measurement_duration_sec', config.measurement_duration_sec)
    config.baseline_measurement_sec = exp.get('baseline_measurement_sec', config.baseline_measurement_sec)
    
    # Models
    for model_name, model_data in raw.get('models', {}).items():
        variants = [
            ModelVariant(
                name=v.get('name', 'fp32'),
                quantization=v.get('quantization')
            )
            for v in model_data.get('variants', [])
        ]
        config.models[model_name] = ModelConfig(
            family=model_data.get('family', ''),
            framework=model_data.get('framework', ''),
            weights=model_data.get('weights', ''),
            variants=variants
        )
    
    # Resolutions
    for res in raw.get('resolutions', []):
        config.resolutions.append(Resolution(
            name=res.get('name', ''),
            width=res.get('width', 640),
            height=res.get('height', 480)
        ))
    
    # Dataset
    ds = raw.get('dataset', {})
    config.dataset_root = ds.get('root_path', config.dataset_root)
    config.annotation_file = ds.get('annotation_file', config.annotation_file)
    config.images_dir = ds.get('images_dir', config.images_dir)
    config.num_eval_images = ds.get('num_eval_images', config.num_eval_images)
    config.num_latency_images = ds.get('num_latency_images', config.num_latency_images)
    
    # Indexing
    idx = raw.get('indexing', {})
    config.db_path = idx.get('db_path', config.db_path)
    config.batch_size = idx.get('batch_size', config.batch_size)
    config.num_synthetic_detections = idx.get('num_synthetic_detections', config.num_synthetic_detections)
    
    # Queries
    q = raw.get('queries', {})
    config.query_repetitions = q.get('repetitions', config.query_repetitions)
    
    # Output
    out = raw.get('output', {})
    config.results_dir = out.get('results_dir', config.results_dir)
    config.logs_dir = out.get('logs_dir', config.logs_dir)
    config.plots_dir = out.get('plots_dir', config.plots_dir)
    
    # Logging
    log = raw.get('logging', {})
    config.power_sample_rate_hz = log.get('power_sample_rate_hz', config.power_sample_rate_hz)
    
    return config


def ensure_directories(config: ExperimentConfig) -> None:
    """Create output directories if they don't exist."""
    for dir_path in [config.results_dir, config.logs_dir, config.plots_dir]:
        Path(dir_path).mkdir(parents=True, exist_ok=True)


def get_condition_id(model_name: str, variant_name: str, resolution_name: str) -> str:
    """Generate unique condition identifier."""
    return f"{model_name}_{variant_name}_{resolution_name}"
