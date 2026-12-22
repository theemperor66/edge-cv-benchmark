"""
Report generation for thesis results.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
import json


class ResultsReport:
    """
    Generate thesis-ready reports from experiment results.
    """
    
    def __init__(self, results_dir: str):
        """
        Initialize report generator.
        
        Args:
            results_dir: Directory containing experiment results.
        """
        self.results_dir = Path(results_dir)
        self.data: Dict[str, pd.DataFrame] = {}
        self._load_results()
    
    def _load_results(self) -> None:
        """Load all result files."""
        for csv_file in self.results_dir.glob('*.csv'):
            name = csv_file.stem.split('_')[0]  # e.g., 'energy', 'latency'
            try:
                self.data[name] = pd.read_csv(csv_file)
                print(f"Loaded {name}: {len(self.data[name])} rows")
            except Exception as e:
                print(f"Failed to load {csv_file}: {e}")
    
    def get_best_models(
        self,
        metric: str = 'efficiency_inf_per_s_per_w',
        n: int = 3
    ) -> pd.DataFrame:
        """Get top N models by a specific metric."""
        if 'energy' not in self.data:
            return pd.DataFrame()
        
        df = self.data['energy']
        if metric not in df.columns:
            return df.head(n)
        
        return df.nlargest(n, metric)
    
    def generate_latex_tables(self, output_dir: str) -> None:
        """Generate LaTeX tables for thesis."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Energy results table
        if 'energy' in self.data:
            self._generate_energy_table(output_path / 'energy_results.tex')
        
        # Latency results table
        if 'latency' in self.data:
            self._generate_latency_table(output_path / 'latency_results.tex')
        
        # Accuracy results table
        if 'accuracy' in self.data:
            self._generate_accuracy_table(output_path / 'accuracy_results.tex')
        
        # Indexing results table
        if 'indexing' in self.data:
            self._generate_indexing_table(output_path / 'indexing_results.tex')
    
    def _generate_energy_table(self, output_path: Path) -> None:
        """Generate LaTeX table for energy results."""
        df = self.data['energy']
        
        # Select relevant columns
        cols = ['model_name', 'variant', 'resolution', 
                'p_compute_w', 'inference_rate', 'energy_per_inference_j',
                'efficiency_inf_per_s_per_w']
        
        available_cols = [c for c in cols if c in df.columns]
        subset = df[available_cols].copy()
        
        # Group by condition and compute mean ± std
        if 'repetition' in df.columns:
            group_cols = ['model_name', 'variant', 'resolution']
            agg_cols = [c for c in available_cols if c not in group_cols]
            
            grouped = df.groupby(group_cols)[agg_cols].agg(['mean', 'std'])
            grouped.columns = ['_'.join(col).strip() for col in grouped.columns.values]
            subset = grouped.reset_index()
        
        # Rename columns for LaTeX
        rename_map = {
            'model_name': 'Model',
            'variant': 'Variant',
            'resolution': 'Res.',
            'p_compute_w': r'$P_{compute}$ (W)',
            'p_compute_w_mean': r'$P_{compute}$ (W)',
            'inference_rate': 'Inf/s',
            'inference_rate_mean': 'Inf/s',
            'energy_per_inference_j': r'$E_{inf}$ (J)',
            'energy_per_inference_j_mean': r'$E_{inf}$ (J)',
            'efficiency_inf_per_s_per_w': 'Eff (inf/s/W)',
            'efficiency_inf_per_s_per_w_mean': 'Eff (inf/s/W)',
        }
        
        subset = subset.rename(columns={k: v for k, v in rename_map.items() if k in subset.columns})
        
        # Generate LaTeX
        latex = subset.to_latex(
            index=False,
            escape=False,
            float_format='%.3f',
            caption='Energy measurement results for each model configuration.',
            label='tab:energy_results'
        )
        
        with open(output_path, 'w') as f:
            f.write(latex)
        
        print(f"Generated {output_path}")
    
    def _generate_latency_table(self, output_path: Path) -> None:
        """Generate LaTeX table for latency results."""
        df = self.data['latency']
        
        cols = ['model_name', 'variant', 'resolution',
                'mean_latency_ms', 'std_latency_ms', 'p95_latency_ms',
                'theoretical_fps', 'cpu_percent_mean']
        
        available_cols = [c for c in cols if c in df.columns]
        subset = df[available_cols].copy()
        
        rename_map = {
            'model_name': 'Model',
            'variant': 'Variant', 
            'resolution': 'Res.',
            'mean_latency_ms': 'Mean (ms)',
            'std_latency_ms': 'Std (ms)',
            'p95_latency_ms': 'P95 (ms)',
            'theoretical_fps': 'FPS',
            'cpu_percent_mean': r'CPU (\%)',
        }
        
        subset = subset.rename(columns={k: v for k, v in rename_map.items() if k in subset.columns})
        
        latex = subset.to_latex(
            index=False,
            escape=False,
            float_format='%.2f',
            caption='Latency measurement results for each model configuration.',
            label='tab:latency_results'
        )
        
        with open(output_path, 'w') as f:
            f.write(latex)
        
        print(f"Generated {output_path}")
    
    def _generate_accuracy_table(self, output_path: Path) -> None:
        """Generate LaTeX table for accuracy results."""
        df = self.data['accuracy']
        
        cols = ['model_name', 'variant', 'resolution',
                'map_50', 'map_50_95', 'precision', 'recall']
        
        available_cols = [c for c in cols if c in df.columns]
        subset = df[available_cols].copy()
        
        rename_map = {
            'model_name': 'Model',
            'variant': 'Variant',
            'resolution': 'Res.',
            'map_50': 'mAP@0.5',
            'map_50_95': 'mAP@[.5:.95]',
            'precision': 'Precision',
            'recall': 'Recall',
        }
        
        subset = subset.rename(columns={k: v for k, v in rename_map.items() if k in subset.columns})
        
        latex = subset.to_latex(
            index=False,
            escape=False,
            float_format='%.4f',
            caption='Detection accuracy results for each model configuration.',
            label='tab:accuracy_results'
        )
        
        with open(output_path, 'w') as f:
            f.write(latex)
        
        print(f"Generated {output_path}")
    
    def _generate_indexing_table(self, output_path: Path) -> None:
        """Generate LaTeX table for indexing overhead results."""
        df = self.data['indexing']
        
        cols = ['model_name', 'variant',
                'p_compute_det_only_w', 'p_compute_det_idx_w', 'p_compute_idx_overhead_w',
                'energy_per_inf_det_only_j', 'energy_per_inf_det_idx_j']
        
        available_cols = [c for c in cols if c in df.columns]
        subset = df[available_cols].copy()
        
        rename_map = {
            'model_name': 'Model',
            'variant': 'Variant',
            'p_compute_det_only_w': r'$P_{det}$ (W)',
            'p_compute_det_idx_w': r'$P_{det+idx}$ (W)',
            'p_compute_idx_overhead_w': r'$\Delta P$ (W)',
            'energy_per_inf_det_only_j': r'$E_{det}$ (J)',
            'energy_per_inf_det_idx_j': r'$E_{det+idx}$ (J)',
        }
        
        subset = subset.rename(columns={k: v for k, v in rename_map.items() if k in subset.columns})
        
        latex = subset.to_latex(
            index=False,
            escape=False,
            float_format='%.4f',
            caption='Indexing overhead comparison for selected models.',
            label='tab:indexing_results'
        )
        
        with open(output_path, 'w') as f:
            f.write(latex)
        
        print(f"Generated {output_path}")
    
    def generate_summary_markdown(self, output_path: str) -> None:
        """Generate a markdown summary of results."""
        lines = [
            "# Experiment Results Summary",
            f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
        ]
        
        # Energy summary
        if 'energy' in self.data:
            df = self.data['energy']
            lines.append("## Energy Efficiency")
            lines.append("")
            
            if 'efficiency_inf_per_s_per_w' in df.columns:
                best = df.loc[df['efficiency_inf_per_s_per_w'].idxmax()]
                lines.append(f"**Best efficiency:** {best['model_name']} ({best['variant']}) "
                           f"@ {best.get('resolution', 'N/A')}")
                lines.append(f"  - Efficiency: {best['efficiency_inf_per_s_per_w']:.2f} inf/s/W")
                lines.append(f"  - Energy/inf: {best['energy_per_inference_j']:.4f} J")
            lines.append("")
        
        # Latency summary  
        if 'latency' in self.data:
            df = self.data['latency']
            lines.append("## Latency")
            lines.append("")
            
            if 'mean_latency_ms' in df.columns:
                fastest = df.loc[df['mean_latency_ms'].idxmin()]
                lines.append(f"**Fastest:** {fastest['model_name']} ({fastest['variant']}) "
                           f"@ {fastest.get('resolution', 'N/A')}")
                lines.append(f"  - Mean latency: {fastest['mean_latency_ms']:.2f} ms")
                lines.append(f"  - Theoretical FPS: {fastest.get('theoretical_fps', 1000/fastest['mean_latency_ms']):.1f}")
            lines.append("")
        
        # Accuracy summary
        if 'accuracy' in self.data:
            df = self.data['accuracy']
            lines.append("## Accuracy")
            lines.append("")
            
            if 'map_50' in df.columns:
                best = df.loc[df['map_50'].idxmax()]
                lines.append(f"**Best accuracy:** {best['model_name']} ({best['variant']}) "
                           f"@ {best.get('resolution', 'N/A')}")
                lines.append(f"  - mAP@0.5: {best['map_50']:.4f}")
                lines.append(f"  - mAP@[.5:.95]: {best.get('map_50_95', 'N/A')}")
            lines.append("")
        
        # Trade-off analysis
        lines.append("## Trade-off Analysis")
        lines.append("")
        lines.append("See generated plots for visual analysis of:")
        lines.append("- Accuracy vs. Energy (`accuracy_vs_energy.png`)")
        lines.append("- FPS vs. Power (`fps_vs_power.png`)")
        lines.append("- Pareto Frontier (`pareto_frontier.png`)")
        lines.append("")
        
        # Write to file
        with open(output_path, 'w') as f:
            f.write('\n'.join(lines))
        
        print(f"Generated summary: {output_path}")
    
    def generate_json_summary(self, output_path: str) -> None:
        """Generate JSON summary for programmatic access."""
        summary = {
            'generated_at': datetime.now().isoformat(),
            'datasets': {},
        }
        
        for name, df in self.data.items():
            summary['datasets'][name] = {
                'num_rows': len(df),
                'columns': list(df.columns),
            }
            
            # Add summary stats for numeric columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                summary['datasets'][name]['stats'] = {}
                for col in numeric_cols:
                    summary['datasets'][name]['stats'][col] = {
                        'mean': float(df[col].mean()),
                        'std': float(df[col].std()),
                        'min': float(df[col].min()),
                        'max': float(df[col].max()),
                    }
        
        with open(output_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"Generated JSON summary: {output_path}")
