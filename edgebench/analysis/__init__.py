"""Analysis and plotting modules."""

from .plots import (
    plot_accuracy_vs_energy,
    plot_fps_vs_power,
    plot_latency_comparison,
    plot_indexing_overhead,
    create_summary_table,
)
from .report import ResultsReport

__all__ = [
    'plot_accuracy_vs_energy',
    'plot_fps_vs_power',
    'plot_latency_comparison',
    'plot_indexing_overhead',
    'create_summary_table',
    'ResultsReport',
]
