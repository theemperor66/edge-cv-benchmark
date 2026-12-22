"""
Energy calculation utilities.

Converts power measurements and inference counts into energy metrics.
"""

from dataclasses import dataclass
from typing import List, Optional
from .power_meter import PowerReading


@dataclass
class EnergyMetrics:
    """Computed energy metrics for an experiment run."""
    
    # Power measurements (Watts)
    p_base_w: float  # Baseline power (idle system)
    p_total_w: float  # Total power during experiment
    p_compute_w: float  # Compute power = p_total - p_base
    
    # Experiment parameters
    duration_sec: float
    num_inferences: int
    
    # Derived metrics
    inference_rate: float  # inferences per second
    energy_per_inference_j: float  # Joules per inference
    inferences_per_joule: float  # Efficiency metric
    efficiency_inf_per_s_per_w: float  # inf/s/W
    
    # Total energy
    total_energy_j: float  # Total compute energy in Joules
    
    def to_dict(self) -> dict:
        """Convert to dictionary for logging."""
        return {
            'p_base_w': self.p_base_w,
            'p_total_w': self.p_total_w,
            'p_compute_w': self.p_compute_w,
            'duration_sec': self.duration_sec,
            'num_inferences': self.num_inferences,
            'inference_rate': self.inference_rate,
            'energy_per_inference_j': self.energy_per_inference_j,
            'inferences_per_joule': self.inferences_per_joule,
            'efficiency_inf_per_s_per_w': self.efficiency_inf_per_s_per_w,
            'total_energy_j': self.total_energy_j,
        }


class EnergyCalculator:
    """
    Calculator for energy metrics from power measurements.
    
    Usage:
        calculator = EnergyCalculator(p_base_w=3.5)
        metrics = calculator.compute_metrics(
            p_total_w=6.2,
            duration_sec=180,
            num_inferences=500
        )
    """
    
    def __init__(self, p_base_w: float):
        """
        Initialize with baseline power.
        
        Args:
            p_base_w: Baseline power in Watts (measured at idle).
        """
        self.p_base_w = p_base_w
    
    def set_baseline(self, p_base_w: float) -> None:
        """Update baseline power."""
        self.p_base_w = p_base_w
    
    def compute_metrics(
        self,
        p_total_w: float,
        duration_sec: float,
        num_inferences: int
    ) -> EnergyMetrics:
        """
        Compute energy metrics from a measurement run.
        
        Args:
            p_total_w: Average total power during the run (Watts).
            duration_sec: Duration of the measurement run (seconds).
            num_inferences: Number of inferences completed.
        
        Returns:
            EnergyMetrics with all computed values.
        """
        # Compute power
        p_compute_w = max(0, p_total_w - self.p_base_w)
        
        # Inference rate
        inference_rate = num_inferences / duration_sec if duration_sec > 0 else 0
        
        # Energy per inference
        # E = P * t / n = P / r
        if inference_rate > 0:
            energy_per_inference_j = p_compute_w / inference_rate
            inferences_per_joule = 1.0 / energy_per_inference_j if energy_per_inference_j > 0 else 0
        else:
            energy_per_inference_j = 0
            inferences_per_joule = 0
        
        # Efficiency: inferences per second per Watt
        efficiency = inference_rate / p_compute_w if p_compute_w > 0 else 0
        
        # Total compute energy
        total_energy_j = p_compute_w * duration_sec
        
        return EnergyMetrics(
            p_base_w=self.p_base_w,
            p_total_w=p_total_w,
            p_compute_w=p_compute_w,
            duration_sec=duration_sec,
            num_inferences=num_inferences,
            inference_rate=inference_rate,
            energy_per_inference_j=energy_per_inference_j,
            inferences_per_joule=inferences_per_joule,
            efficiency_inf_per_s_per_w=efficiency,
            total_energy_j=total_energy_j,
        )
    
    def compute_from_readings(
        self,
        readings: List[PowerReading],
        num_inferences: int
    ) -> EnergyMetrics:
        """
        Compute metrics from a list of power readings.
        
        Args:
            readings: List of PowerReading objects from the measurement period.
            num_inferences: Number of inferences completed.
        
        Returns:
            EnergyMetrics with all computed values.
        """
        if not readings:
            raise ValueError("No power readings provided")
        
        # Compute average power
        p_total_w = sum(r.power_w for r in readings) / len(readings)
        
        # Compute duration
        duration_sec = readings[-1].timestamp - readings[0].timestamp
        
        return self.compute_metrics(p_total_w, duration_sec, num_inferences)


def compute_indexing_overhead(
    metrics_det_only: EnergyMetrics,
    metrics_det_idx: EnergyMetrics,
    num_detections: int
) -> dict:
    """
    Compute the energy overhead of indexing on top of detection.
    
    Args:
        metrics_det_only: Metrics from detection-only run.
        metrics_det_idx: Metrics from detection + indexing run.
        num_detections: Number of detections that were indexed.
    
    Returns:
        Dictionary with indexing overhead metrics.
    """
    # Additional compute power for indexing
    p_idx_overhead_w = metrics_det_idx.p_compute_w - metrics_det_only.p_compute_w
    
    # Energy used by indexing
    total_idx_energy_j = p_idx_overhead_w * metrics_det_idx.duration_sec
    
    # Energy per indexed detection
    energy_per_detection_j = total_idx_energy_j / num_detections if num_detections > 0 else 0
    
    # Throughput impact
    throughput_ratio = metrics_det_idx.inference_rate / metrics_det_only.inference_rate if metrics_det_only.inference_rate > 0 else 0
    throughput_reduction_pct = (1 - throughput_ratio) * 100
    
    return {
        'p_compute_det_only_w': metrics_det_only.p_compute_w,
        'p_compute_det_idx_w': metrics_det_idx.p_compute_w,
        'p_idx_overhead_w': p_idx_overhead_w,
        'total_idx_energy_j': total_idx_energy_j,
        'energy_per_detection_idx_j': energy_per_detection_j,
        'inference_rate_det_only': metrics_det_only.inference_rate,
        'inference_rate_det_idx': metrics_det_idx.inference_rate,
        'throughput_reduction_pct': throughput_reduction_pct,
        'num_detections': num_detections,
    }


def joules_to_wh(joules: float) -> float:
    """Convert Joules to Watt-hours."""
    return joules / 3600


def wh_to_joules(wh: float) -> float:
    """Convert Watt-hours to Joules."""
    return wh * 3600
