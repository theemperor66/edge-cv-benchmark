#!/usr/bin/env python3
"""
Merge baseline (latency/energy) and accuracy results into consolidated format.
Creates a new results folder with combined data.
"""

import csv
import json
import os
from pathlib import Path
from datetime import datetime

def load_baseline_results(csv_path):
    """Load baseline CSV results."""
    results = {}
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            model = row['model']
            if model:
                results[model] = {
                    'mean_latency_ms': float(row['mean_latency_ms']),
                    'median_latency_ms': float(row['median_latency_ms']),
                    'std_latency_ms': float(row['std_latency_ms']),
                    'min_latency_ms': float(row['min_latency_ms']),
                    'max_latency_ms': float(row['max_latency_ms']),
                    'p95_latency_ms': float(row['p95_latency_ms']),
                    'theoretical_fps': float(row['theoretical_fps']),
                    'inference_rate': float(row['inference_rate']),
                    'energy_per_inference_j': float(row['energy_per_inference_j']),
                    'inferences_per_joule': float(row['inferences_per_joule']),
                    'p_base_w': float(row['p_base_w']),
                    'p_compute_w': float(row['p_compute_w']),
                    'p_total_w': float(row['p_total_w']),
                    'resolution': row['resolution'],
                    'variant': row['variant'],
                    'timestamp': row['timestamp']
                }
    return results

def load_accuracy_results(json_path):
    """Load accuracy JSON results."""
    with open(json_path, 'r') as f:
        return json.load(f)

def merge_results(baseline_results, accuracy_results):
    """Merge baseline and accuracy results."""
    merged = {}
    
    # Get all unique models
    all_models = set(baseline_results.keys()) | set(accuracy_results.keys())
    
    for model in sorted(all_models):
        merged[model] = {}
        
        # Add baseline data if available
        if model in baseline_results:
            merged[model].update(baseline_results[model])
        
        # Add accuracy data if available
        if model in accuracy_results:
            acc_data = accuracy_results[model]
            if 'error' not in acc_data:
                merged[model].update({
                    'map_50': acc_data['map_50'],
                    'map_50_95': acc_data['map_50_95'],
                    'precision': acc_data['precision'],
                    'recall': acc_data['recall'],
                    'num_images': acc_data['num_images'],
                    'num_predictions': acc_data['num_predictions'],
                    'num_ground_truth': acc_data['num_ground_truth'],
                    'true_positives': acc_data['true_positives'],
                    'false_positives': acc_data['false_positives'],
                    'false_negatives': acc_data['false_negatives'],
                })
            else:
                merged[model]['accuracy_error'] = acc_data['error']
    
    return merged

def save_merged_results(merged_results, output_dir):
    """Save merged results to JSON and CSV."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save as JSON
    json_path = output_dir / 'merged_results.json'
    with open(json_path, 'w') as f:
        json.dump(merged_results, f, indent=2)
    print(f"Saved JSON: {json_path}")
    
    # Save as CSV
    csv_path = output_dir / 'merged_results.csv'
    
    # Determine all possible fields
    all_fields = set()
    for data in merged_results.values():
        all_fields.update(data.keys())
    
    fieldnames = ['model'] + sorted(all_fields)
    
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for model, data in sorted(merged_results.items()):
            row = {'model': model}
            row.update(data)
            writer.writerow(row)
    print(f"Saved CSV: {csv_path}")
    
    # Print summary
    print(f"\n{'='*60}")
    print("Summary:")
    print(f"{'='*60}")
    
    has_baseline = sum(1 for d in merged_results.values() if 'mean_latency_ms' in d)
    has_accuracy = sum(1 for d in merged_results.values() if 'map_50' in d)
    has_both = sum(1 for d in merged_results.values() if 'mean_latency_ms' in d and 'map_50' in d)
    
    print(f"Total models: {len(merged_results)}")
    print(f"  With baseline data: {has_baseline}")
    print(f"  With accuracy data: {has_accuracy}")
    print(f"  With both: {has_both}")
    print()
    
    # Show models with missing data
    missing_baseline = [m for m, d in merged_results.items() if 'mean_latency_ms' not in d]
    missing_accuracy = [m for m, d in merged_results.items() if 'map_50' not in d]
    
    if missing_baseline:
        print(f"Missing baseline data: {', '.join(missing_baseline)}")
    if missing_accuracy:
        print(f"Missing accuracy data: {', '.join(missing_accuracy)}")

def main():
    # Paths
    baseline_csv = 'results/stage1/baseline_fp32_results.csv'
    accuracy_json = 'results/stage1/accuracy_results_val.json'
    output_dir = 'results/stage1/consolidated'
    
    print("Loading results...")
    baseline_results = load_baseline_results(baseline_csv)
    accuracy_results = load_accuracy_results(accuracy_json)
    
    print(f"  Baseline: {len(baseline_results)} models")
    print(f"  Accuracy: {len(accuracy_results)} models")
    
    print("\nMerging results...")
    merged_results = merge_results(baseline_results, accuracy_results)
    
    print("\nSaving merged results...")
    save_merged_results(merged_results, output_dir)

if __name__ == "__main__":
    main()
