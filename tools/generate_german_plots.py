
import json
import csv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

def load_data(accuracy_path, performance_path):
    # Load Accuracy
    with open(accuracy_path, 'r') as f:
        acc_data = json.load(f)
    
    # Load Performance
    perf_data = pd.read_csv(performance_path)
    
    # Merge
    merged = []
    
    # Define nice display names
    display_names = {
        'mobilenetv3_ssd': 'MobileNetV3-SSD',
        'mobilevitv2_ssd_0.5': 'MobileViTv2-0.5',
        'mobilevitv2_ssd_1.0': 'MobileViTv2-1.0',
        'detr': 'DETR (ResNet50)',
        'yolov5n': 'YOLOv5n',
        'yolov5s': 'YOLOv5s',
        'yolov8n': 'YOLOv8n',
        'yolov8s': 'YOLOv8s',
        'yolo_nas_s': 'YOLO-NAS S'
    }
    
    for model_key in acc_data:
        if model_key not in display_names:
            continue
            
        acc_metrics = acc_data[model_key]
        
        # Find matching row in CSV
        # The CSV has 'model' column
        perf_row = perf_data[perf_data['model'] == model_key]
        
        if len(perf_row) == 0:
            print(f"Warning: No performance data for {model_key}")
            continue
            
        perf_row = perf_row.iloc[0]
        
        merged.append({
            'id': model_key,
            'name': display_names[model_key],
            'map_50': acc_metrics.get('map_50', 0),
            'map_50_95': acc_metrics.get('map_50_95', 0),
            'latency_ms': perf_row['mean_latency_ms'],
            'fps': perf_row['theoretical_fps'],
            'energy_j': perf_row['energy_per_inference_j'],
            'power_w': perf_row['p_compute_w'], # or p_total_w, usually compute power is more relevant for model comparison
            'resolution': perf_row['resolution']
        })
        
    return pd.DataFrame(merged)

def plot_accuracy(df, output_dir):
    plt.figure(figsize=(12, 6))
    x = np.arange(len(df))
    width = 0.35
    
    plt.bar(x - width/2, df['map_50'], width, label='mAP@0.5', color='#4c72b0')
    plt.bar(x + width/2, df['map_50_95'], width, label='mAP@0.5:0.95', color='#55a868')
    
    plt.ylabel('Genauigkeit (mAP)')
    plt.title('Objekterkennungs-Genauigkeit (COCO val2017)')
    plt.xticks(x, df['name'], rotation=45, ha='right')
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'genauigkeit_vergleich.png'), dpi=300)
    plt.close()

def plot_latency_fps(df, output_dir):
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(df))
    width = 0.35
    
    ax1.bar(x - width/2, df['latency_ms'], width, label='Latenz (ms)', color='#c44e52')
    ax1.set_ylabel('Latenz (ms)', color='#c44e52')
    ax1.tick_params(axis='y', labelcolor='#c44e52')
    
    ax2 = ax1.twinx()
    ax2.bar(x + width/2, df['fps'], width, label='FPS', color='#8172b3')
    ax2.set_ylabel('Bilder pro Sekunde (FPS)', color='#8172b3')
    ax2.tick_params(axis='y', labelcolor='#8172b3')
    
    plt.title('Latenz und Durchsatz auf Raspberry Pi 5')
    ax1.set_xticks(x)
    ax1.set_xticklabels(df['name'], rotation=45, ha='right')
    
    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    ax1.grid(axis='y', linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'latenz_fps_vergleich.png'), dpi=300)
    plt.close()

def plot_energy(df, output_dir):
    plt.figure(figsize=(12, 6))
    x = np.arange(len(df))
    
    # Filter out models with 0 energy (if measurement failed)
    df_energy = df[df['energy_j'] > 0]
    x = np.arange(len(df_energy))
    
    bars = plt.bar(x, df_energy['energy_j'], color='#ccb974')
    
    plt.ylabel('Energie pro Inferenz (Joule)')
    plt.title('Energieeffizienz auf Raspberry Pi 5')
    plt.xticks(x, df_energy['name'], rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}J',
                ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'energie_vergleich.png'), dpi=300)
    plt.close()

def plot_tradeoff(df, output_dir):
    plt.figure(figsize=(10, 8))
    
    # Latency vs Accuracy
    # Note: DETR might be an outlier in latency, handle scaling?
    # Let's use log scale for latency if the range is huge
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(df)))
    
    for i, row in df.iterrows():
        plt.scatter(row['latency_ms'], row['map_50_95'], s=100, label=row['name'])
        
    plt.xlabel('Latenz (ms) [niedriger ist besser]')
    plt.ylabel('Genauigkeit (mAP@0.5:0.95) [höher ist besser]')
    plt.title('Genauigkeit vs. Latenz Trade-off')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'tradeoff_latenz_genauigkeit.png'), dpi=300)
    plt.close()

def main():
    base_dir = os.getcwd()
    results_dir = os.path.join(base_dir, 'results')
    plots_dir = os.path.join(base_dir, 'plots')
    
    if not os.path.exists(plots_dir):
        os.makedirs(plots_dir)
        
    accuracy_file = os.path.join(results_dir, 'accuracy_results_val.json')
    performance_file = os.path.join(results_dir, 'baseline_fp32_results.csv')
    
    if not os.path.exists(accuracy_file) or not os.path.exists(performance_file):
        print("Error: Input files not found in results/")
        return
        
    df = load_data(accuracy_file, performance_file)
    
    # Sort by mAP
    df = df.sort_values('map_50_95')
    
    print("Generating German plots...")
    plot_accuracy(df, plots_dir)
    plot_latency_fps(df, plots_dir)
    plot_energy(df, plots_dir)
    plot_tradeoff(df, plots_dir)
    print(f"Plots saved to {plots_dir}")

if __name__ == "__main__":
    main()
