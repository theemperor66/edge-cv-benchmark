"""
Visualization and plotting for experiment results.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Color scheme for model families
FAMILY_COLORS = {
    'yolo': '#1f77b4',
    'mobilenet': '#2ca02c',
    'mobilevit': '#d62728',
}

# Marker styles for variants
VARIANT_MARKERS = {
    'fp32': 'o',
    'int8': 's',
}


def plot_accuracy_vs_energy(
    results_df: pd.DataFrame,
    output_path: Optional[str] = None,
    title: str = "Accuracy vs. Energy Efficiency"
) -> plt.Figure:
    """
    Create scatter plot of mAP@0.5 vs. Energy per inference.
    
    Args:
        results_df: DataFrame with columns: model_name, variant, resolution,
                   map_50, energy_per_inference_j, inference_rate
        output_path: Path to save the figure.
        title: Plot title.
    
    Returns:
        matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Get unique model families
    if 'family' not in results_df.columns:
        results_df['family'] = results_df['model_name'].apply(
            lambda x: 'yolo' if 'yolo' in x.lower() else 
                     'mobilenet' if 'mobile' in x.lower() and 'vit' not in x.lower() else
                     'mobilevit' if 'vit' in x.lower() else 'other'
        )
    
    # Plot each point with smart annotation positioning
    annotations = []
    for _, row in results_df.iterrows():
        family = row.get('family', 'other')
        variant = row.get('variant', 'fp32')
        
        color = FAMILY_COLORS.get(family, '#7f7f7f')
        marker = VARIANT_MARKERS.get(variant, 'o')
        
        ax.scatter(
            row['map_50'],
            row['energy_per_inference_j'],
            c=color,
            marker=marker,
            s=100,
            alpha=0.7,
            edgecolors='black',
            linewidths=0.5
        )
        
        # Annotate with model name and resolution
        label = f"{row['model_name']}_{row['variant']}\n{row['resolution']}"
        
        # Smart positioning to avoid overlaps
        x_pos = row['map_50']
        y_pos = row['energy_per_inference_j']
        
        # Check for potential overlaps with existing annotations
        offset_y = 0
        offset_x = 10
        for ann_x, ann_y, ann_h in annotations:
            # Check if y-coordinates are too close (within 15% of plot height)
            y_diff = abs(y_pos - ann_y)
            y_threshold = (results_df['energy_per_inference_j'].max() - 
                          results_df['energy_per_inference_j'].min()) * 0.15
            
            if y_diff < y_threshold:
                # Offset vertically to avoid overlap
                if y_pos > ann_y:
                    offset_y = ann_h + 5  # Place above
                else:
                    offset_y = -25  # Place below
                break
        
        annotation = ax.annotate(
            label,
            (x_pos, y_pos),
            xytext=(offset_x, offset_y),
            textcoords='offset points',
            fontsize=8,
            alpha=0.8,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7),
            arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0', alpha=0.5)
        )
        
        # Store annotation position and height
        bbox = annotation.get_window_extent()
        annotations.append((x_pos, y_pos, bbox.height))
    
    ax.set_xlabel('mAP@0.5', fontsize=12)
    ax.set_ylabel('Energy per Inference (J)', fontsize=12)
    ax.set_title(title, fontsize=14)
    
    # Add legend for families
    for family, color in FAMILY_COLORS.items():
        ax.scatter([], [], c=color, label=family.upper(), s=100)
    
    # Add legend for variants
    for variant, marker in VARIANT_MARKERS.items():
        ax.scatter([], [], c='gray', marker=marker, label=variant, s=100)
    
    ax.legend(loc='upper right', fontsize=10)
    
    # Ideal corner annotation (high accuracy, low energy)
    ax.annotate(
        '← Better',
        xy=(0.95, 0.05),
        xycoords='axes fraction',
        fontsize=10,
        color='green',
        ha='right'
    )
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {output_path}")
    
    return fig


def plot_fps_vs_power(
    results_df: pd.DataFrame,
    output_path: Optional[str] = None,
    title: str = "FPS vs. Compute Power"
) -> plt.Figure:
    """
    Create bar/line plot of FPS and compute power.
    
    Args:
        results_df: DataFrame with columns: condition_id, inference_rate, p_compute_w
        output_path: Path to save the figure.
        title: Plot title.
    
    Returns:
        matplotlib Figure object.
    """
    fig, ax1 = plt.subplots(figsize=(14, 8))
    
    # Sort by inference rate
    df = results_df.sort_values('inference_rate', ascending=False)
    
    x = np.arange(len(df))
    width = 0.4
    
    # Bar chart for compute power
    bars = ax1.bar(x - width/2, df['p_compute_w'], width, 
                   label='Compute Power (W)', color='steelblue', alpha=0.7)
    ax1.set_ylabel('Compute Power (W)', color='steelblue', fontsize=12)
    ax1.tick_params(axis='y', labelcolor='steelblue')
    
    # Line chart for FPS on secondary axis
    ax2 = ax1.twinx()
    line = ax2.plot(x, df['inference_rate'], 'ro-', label='Inferences/s', 
                    linewidth=2, markersize=8)
    ax2.set_ylabel('Inferences per Second', color='red', fontsize=12)
    ax2.tick_params(axis='y', labelcolor='red')
    
    # X-axis labels
    ax1.set_xticks(x)
    labels = [f"{row['model_name']}\n{row['variant']}\n{row['resolution']}" 
              for _, row in df.iterrows()]
    ax1.set_xticklabels(labels, rotation=45, ha='right', fontsize=10)
    
    ax1.set_xlabel('Model Configuration', fontsize=12)
    ax1.set_title(title, fontsize=14)
    
    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {output_path}")
    
    return fig


def plot_latency_comparison(
    results_df: pd.DataFrame,
    output_path: Optional[str] = None,
    title: str = "Latency Comparison"
) -> plt.Figure:
    """
    Create box/bar plot comparing latencies across models.
    
    Args:
        results_df: DataFrame with latency columns.
        output_path: Path to save the figure.
        title: Plot title.
    
    Returns:
        matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Sort by mean latency
    df = results_df.sort_values('mean_latency_ms')
    
    x = np.arange(len(df))
    
    # Bar chart with error bars
    bars = ax.bar(x, df['mean_latency_ms'], 
                  yerr=df['std_latency_ms'],
                  capsize=4,
                  color='lightcoral',
                  edgecolor='darkred',
                  alpha=0.8)
    
    # Add median line markers
    ax.scatter(x, df['median_latency_ms'], marker='_', s=200, 
               color='black', zorder=5, label='Median')
    
    # Add P95 markers
    ax.scatter(x, df['p95_latency_ms'], marker='^', s=50,
               color='blue', zorder=5, label='P95')
    
    # Labels
    labels = [f"{row['model_name']}\n{row['variant']}\n{row['resolution']}" 
              for _, row in df.iterrows()]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=10)
    
    ax.set_ylabel('Latency (ms)', fontsize=12)
    ax.set_xlabel('Model Configuration', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend()
    
    # Add value labels on bars
    for i, (_, row) in enumerate(df.iterrows()):
        ax.text(i, row['mean_latency_ms'] + row['std_latency_ms'] + 2,
                f"{row['mean_latency_ms']:.1f}ms",
                ha='center', fontsize=8)
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {output_path}")
    
    return fig


def plot_indexing_overhead(
    results_df: pd.DataFrame,
    output_path: Optional[str] = None,
    title: str = "Detection vs. Detection + Indexing"
) -> plt.Figure:
    """
    Create comparison plot for indexing overhead.
    
    Args:
        results_df: DataFrame with detection-only and detection+indexing metrics.
        output_path: Path to save the figure.
        title: Plot title.
    
    Returns:
        matplotlib Figure object.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    x = np.arange(len(results_df))
    width = 0.35
    
    # Left plot: Energy per inference
    ax1 = axes[0]
    ax1.bar(x - width/2, results_df['energy_per_inf_det_only_j'], width,
            label='Detection Only', color='steelblue', alpha=0.8)
    ax1.bar(x + width/2, results_df['energy_per_inf_det_idx_j'], width,
            label='Detection + Indexing', color='coral', alpha=0.8)
    
    ax1.set_ylabel('Energy per Inference (J)', fontsize=12)
    ax1.set_xlabel('Model', fontsize=12)
    ax1.set_title('Energy Comparison', fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{row['model_name']}\n{row['variant']}" 
                         for _, row in results_df.iterrows()],
                        rotation=45, ha='right', fontsize=10)
    ax1.legend()
    
    # Right plot: Inference rate
    ax2 = axes[1]
    ax2.bar(x - width/2, results_df['inference_rate_det_only'], width,
            label='Detection Only', color='steelblue', alpha=0.8)
    ax2.bar(x + width/2, results_df['inference_rate_det_idx'], width,
            label='Detection + Indexing', color='coral', alpha=0.8)
    
    ax2.set_ylabel('Inferences per Second', fontsize=12)
    ax2.set_xlabel('Model', fontsize=12)
    ax2.set_title('Throughput Comparison', fontsize=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{row['model_name']}\n{row['variant']}" 
                         for _, row in results_df.iterrows()],
                        rotation=45, ha='right', fontsize=10)
    ax2.legend()
    
    plt.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {output_path}")
    
    return fig


def plot_pareto_frontier(
    results_df: pd.DataFrame,
    x_col: str = 'map_50',
    y_col: str = 'energy_per_inference_j',
    output_path: Optional[str] = None,
    title: str = "Pareto Frontier: Accuracy vs. Energy"
) -> plt.Figure:
    """
    Create Pareto frontier plot.
    
    Args:
        results_df: DataFrame with x and y metrics.
        x_col: Column for x-axis (to maximize).
        y_col: Column for y-axis (to minimize).
        output_path: Path to save the figure.
        title: Plot title.
    
    Returns:
        matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Find Pareto-optimal points
    df = results_df.sort_values(x_col, ascending=False)
    pareto_points = []
    min_y = float('inf')
    
    for idx, row in df.iterrows():
        if row[y_col] < min_y:
            min_y = row[y_col]
            pareto_points.append(idx)
    
    pareto_df = df.loc[pareto_points]
    
    # Plot all points
    ax.scatter(results_df[x_col], results_df[y_col],
               c='lightgray', s=100, alpha=0.5, label='All configurations')
    
    # Highlight Pareto points
    ax.scatter(pareto_df[x_col], pareto_df[y_col],
               c='red', s=150, marker='*', label='Pareto optimal', zorder=5)
    
    # Connect Pareto points
    pareto_sorted = pareto_df.sort_values(x_col)
    ax.plot(pareto_sorted[x_col], pareto_sorted[y_col],
            'r--', alpha=0.5, linewidth=2)
    
    # Annotate Pareto points with smart positioning
    annotations = []
    for idx, row in pareto_df.iterrows():
        label = f"{row['model_name']}_{row['variant']}"
        
        # Smart positioning to avoid overlaps
        x_pos = row[x_col]
        y_pos = row[y_col]
        
        # Check for potential overlaps with existing annotations
        offset_y = 0
        offset_x = 10
        for ann_x, ann_y, ann_h in annotations:
            # Check if y-coordinates are too close (within 15% of plot height)
            y_diff = abs(y_pos - ann_y)
            y_threshold = (results_df[y_col].max() - 
                          results_df[y_col].min()) * 0.15
            
            if y_diff < y_threshold:
                # Offset vertically to avoid overlap
                if y_pos > ann_y:
                    offset_y = ann_h + 5  # Place above
                else:
                    offset_y = -25  # Place below
                break
        
        annotation = ax.annotate(label, (x_pos, y_pos),
                   xytext=(offset_x, offset_y), textcoords='offset points',
                   fontsize=9, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                   arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0', alpha=0.5))
        
        # Store annotation position and height
        bbox = annotation.get_window_extent()
        annotations.append((x_pos, y_pos, bbox.height))
    
    ax.set_xlabel(x_col.replace('_', ' ').title(), fontsize=12)
    ax.set_ylabel(y_col.replace('_', ' ').title(), fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend()
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {output_path}")
    
    return fig


def create_summary_table(
    results_df: pd.DataFrame,
    output_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Create a summary table suitable for thesis.
    
    Args:
        results_df: DataFrame with all experiment results.
        output_path: Path to save the table (CSV or LaTeX).
    
    Returns:
        Summary DataFrame.
    """
    # Select and rename columns for thesis table
    summary_cols = {
        'model_name': 'Model',
        'variant': 'Variant',
        'resolution': 'Resolution',
        'map_50': 'mAP@0.5',
        'mean_latency_ms': 'Latency (ms)',
        'theoretical_fps': 'FPS',
        'p_compute_w': 'P_compute (W)',
        'energy_per_inference_j': 'E/inf (J)',
        'efficiency_inf_per_s_per_w': 'Eff (inf/s/W)',
    }
    
    available_cols = [c for c in summary_cols.keys() if c in results_df.columns]
    summary = results_df[available_cols].copy()
    summary = summary.rename(columns={c: summary_cols[c] for c in available_cols})
    
    # Round numeric columns
    numeric_cols = summary.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if 'mAP' in col or 'Eff' in col:
            summary[col] = summary[col].round(4)
        elif 'E/inf' in col:
            summary[col] = summary[col].round(4)
        else:
            summary[col] = summary[col].round(2)
    
    # Sort by efficiency
    if 'Eff (inf/s/W)' in summary.columns:
        summary = summary.sort_values('Eff (inf/s/W)', ascending=False)
    
    if output_path:
        if output_path.endswith('.tex'):
            summary.to_latex(output_path, index=False, escape=False)
        else:
            summary.to_csv(output_path, index=False)
        print(f"Saved summary table to {output_path}")
    
    return summary


def create_all_plots(
    results_dir: str,
    output_dir: str
) -> None:
    """
    Generate all standard plots from experiment results.
    
    Args:
        results_dir: Directory containing result CSV files.
        output_dir: Directory to save plots.
    """
    results_path = Path(results_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load result files
    # Prioritize combined files if they exist
    energy_file = results_path / 'energy_combined.csv'
    if not energy_file.exists():
        files = sorted(list(results_path.glob('energy_*.csv')))
        energy_file = files[-1] if files else None
    
    latency_file = results_path / 'latency_combined.csv'
    if not latency_file.exists():
        files = sorted(list(results_path.glob('latency_*.csv')))
        latency_file = files[-1] if files else None

    accuracy_file = results_path / 'accuracy_combined.csv'
    if not accuracy_file.exists():
        files = sorted(list(results_path.glob('accuracy_*.csv')))
        accuracy_file = files[-1] if files else None

    indexing_file = results_path / 'indexing_combined.csv'
    if not indexing_file.exists():
        files = sorted(list(results_path.glob('indexing_*.csv')))
        indexing_file = files[-1] if files else None
    
    # Merge results if available
    dfs = []
    if energy_file and energy_file.exists():
        print(f"Loading energy data from {energy_file.name}")
        energy_df = pd.read_csv(energy_file)
        dfs.append(('energy', energy_df))
    if latency_file and latency_file.exists():
        print(f"Loading latency data from {latency_file.name}")
        latency_df = pd.read_csv(latency_file)
        dfs.append(('latency', latency_df))
    if accuracy_file and accuracy_file.exists():
        print(f"Loading accuracy data from {accuracy_file.name}")
        accuracy_df = pd.read_csv(accuracy_file)
        dfs.append(('accuracy', accuracy_df))
    
    if not dfs:
        print("No result files found.")
        return
    
    # Merge on condition_id if possible
    merged_df = dfs[0][1]
    for name, df in dfs[1:]:
        # Merge on common identifying columns to avoid duplication and NaNs
        on_cols = [c for c in ['condition_id', 'model_name', 'variant', 'resolution'] 
                   if c in merged_df.columns and c in df.columns]
        
        if on_cols:
            merged_df = merged_df.merge(df, on=on_cols, how='outer', suffixes=('', f'_{name}'))
    
    # Clean up model_name if it became NaN (though merge on keys should prevent this for matching rows)
    # For non-matching rows, ensure we have a model_name string
    if 'model_name' in merged_df.columns:
        merged_df['model_name'] = merged_df['model_name'].fillna('unknown').astype(str)
    
    # Create aggregated DataFrame for bar charts and summary table
    # Group by identifying columns and take the mean of numeric columns
    group_cols = ['condition_id', 'model_name', 'variant', 'resolution']
    available_group_cols = [c for c in group_cols if c in merged_df.columns]
    
    if available_group_cols:
        aggregated_df = merged_df.groupby(available_group_cols, as_index=False).mean(numeric_only=True)
        # Re-merge any non-numeric info if needed (like family) but grouped by mean handles numeric well.
    else:
        aggregated_df = merged_df.copy()

    # Generate plots
    print("Generating plots...")
    
    # Use full data (merged_df) for scatter plots to show variance
    if 'map_50' in merged_df.columns and 'energy_per_inference_j' in merged_df.columns:
        plot_accuracy_vs_energy(merged_df, str(output_path / 'accuracy_vs_energy.png'))
        plot_pareto_frontier(merged_df, output_path=str(output_path / 'pareto_frontier.png'))
    
    # Use aggregated data for bar charts to avoid duplicate bars
    if 'inference_rate' in aggregated_df.columns and 'p_compute_w' in aggregated_df.columns:
        plot_fps_vs_power(aggregated_df, str(output_path / 'fps_vs_power.png'))
    
    if 'mean_latency_ms' in aggregated_df.columns:
        plot_latency_comparison(aggregated_df, str(output_path / 'latency_comparison.png'))
    
    if indexing_file and indexing_file.exists():
        print(f"Loading indexing data from {indexing_file.name}")
        indexing_df = pd.read_csv(indexing_file)
        plot_indexing_overhead(indexing_df, str(output_path / 'indexing_overhead.png'))
    
    # Create summary table from aggregated data
    create_summary_table(aggregated_df, str(output_path / 'summary_table.csv'))
    create_summary_table(aggregated_df, str(output_path / 'summary_table.tex'))
    
    print(f"All plots saved to {output_path}")
