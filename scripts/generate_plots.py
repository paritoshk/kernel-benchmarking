#!/usr/bin/env python3
"""
Generate visualizations from benchmark results using Seaborn.
"""
import argparse
from pathlib import Path

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def set_style():
    """Set consistent plot styling."""
    sns.set_theme(style="whitegrid", palette="husl")
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12


def plot_attention_throughput(df: pd.DataFrame, output_dir: Path):
    """Plot attention throughput vs sequence length."""
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Filter to a specific config for clarity
    plot_df = df[
        (df['config_batch_size'] == 4) & 
        (df['config_num_heads'] == 16) &
        (df['config_head_dim'] == 64) &
        (df['config_dtype'] == 'float16')
    ].copy()
    
    if plot_df.empty:
        # Fallback to whatever data we have
        plot_df = df[df['config_dtype'] == 'float16'].copy()
    
    sns.lineplot(
        data=plot_df,
        x='config_seq_len',
        y='throughput_tflops',
        hue='implementation',
        marker='o',
        markersize=10,
        linewidth=2.5,
        ax=ax,
    )
    
    ax.set_xlabel('Sequence Length')
    ax.set_ylabel('Throughput (TFLOPS)')
    ax.set_title('Attention Throughput vs Sequence Length\n(batch=4, heads=16, head_dim=64, fp16)')
    ax.legend(title='Implementation', loc='upper left')
    ax.set_xscale('log', base=2)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'attention_throughput.png', dpi=150)
    plt.close()
    print(f"  Saved: attention_throughput.png")


def plot_attention_memory(df: pd.DataFrame, output_dir: Path):
    """Plot attention memory usage vs sequence length."""
    fig, ax = plt.subplots(figsize=(14, 8))
    
    plot_df = df[
        (df['config_batch_size'] == 4) & 
        (df['config_num_heads'] == 16) &
        (df['config_dtype'] == 'float16')
    ].copy()
    
    if plot_df.empty:
        plot_df = df[df['config_dtype'] == 'float16'].copy()
    
    sns.lineplot(
        data=plot_df,
        x='config_seq_len',
        y='memory_allocated_gb',
        hue='implementation',
        marker='s',
        markersize=10,
        linewidth=2.5,
        ax=ax,
    )
    
    ax.set_xlabel('Sequence Length')
    ax.set_ylabel('Memory Allocated (GB)')
    ax.set_title('Attention Memory Usage vs Sequence Length\n(O(N²) vs O(N) scaling)')
    ax.legend(title='Implementation', loc='upper left')
    ax.set_xscale('log', base=2)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'attention_memory.png', dpi=150)
    plt.close()
    print(f"  Saved: attention_memory.png")


def plot_attention_latency_heatmap(df: pd.DataFrame, output_dir: Path):
    """Plot attention latency heatmap across implementations and seq lengths."""
    # Pivot for heatmap
    pivot_df = df[df['config_dtype'] == 'float16'].pivot_table(
        values='latency_mean_ms',
        index='implementation',
        columns='config_seq_len',
        aggfunc='mean',
    )
    
    if pivot_df.empty:
        print("  Skipping latency heatmap (no data)")
        return
    
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(
        pivot_df,
        annot=True,
        fmt='.2f',
        cmap='YlOrRd',
        ax=ax,
        cbar_kws={'label': 'Latency (ms)'},
    )
    
    ax.set_xlabel('Sequence Length')
    ax.set_ylabel('Implementation')
    ax.set_title('Attention Latency Heatmap (ms)')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'attention_latency_heatmap.png', dpi=150)
    plt.close()
    print(f"  Saved: attention_latency_heatmap.png")


def plot_gemm_throughput(df: pd.DataFrame, output_dir: Path):
    """Plot GEMM throughput for different matrix sizes."""
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Create matrix size label
    df = df.copy()
    df['matrix_size'] = df['config_M'].astype(str) + 'x' + df['config_K'].astype(str)
    
    plot_df = df[df['config_dtype'] == 'float16']
    
    sns.barplot(
        data=plot_df,
        x='matrix_size',
        y='throughput_tflops',
        hue='implementation',
        ax=ax,
    )
    
    ax.set_xlabel('Matrix Size (M x K)')
    ax.set_ylabel('Throughput (TFLOPS)')
    ax.set_title('GEMM Throughput Comparison (FP16)')
    ax.legend(title='Implementation')
    
    # Add H100 theoretical peak line
    h100_peak_fp16 = 989.4  # TFLOPS for H100 PCIe
    ax.axhline(y=h100_peak_fp16, color='red', linestyle='--', 
               label=f'H100 Peak ({h100_peak_fp16} TFLOPS)', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'gemm_throughput.png', dpi=150)
    plt.close()
    print(f"  Saved: gemm_throughput.png")


def plot_gemm_efficiency(df: pd.DataFrame, output_dir: Path):
    """Plot GEMM efficiency (% of peak) vs matrix size."""
    fig, ax = plt.subplots(figsize=(14, 8))
    
    df = df.copy()
    df['matrix_size'] = df['config_M'].astype(str) + 'x' + df['config_K'].astype(str)
    
    # Calculate efficiency
    h100_peak = {
        'float16': 989.4,
        'bfloat16': 989.4,
        'float32': 51.0,
    }
    
    df['efficiency_pct'] = df.apply(
        lambda row: 100 * row['throughput_tflops'] / h100_peak.get(row['config_dtype'], 989.4),
        axis=1
    )
    
    plot_df = df[df['config_dtype'] == 'float16']
    
    sns.barplot(
        data=plot_df,
        x='matrix_size',
        y='efficiency_pct',
        hue='implementation',
        ax=ax,
    )
    
    ax.set_xlabel('Matrix Size (M x K)')
    ax.set_ylabel('Efficiency (% of H100 Peak)')
    ax.set_title('GEMM Efficiency: % of H100 Theoretical Peak (FP16)')
    ax.legend(title='Implementation')
    ax.set_ylim(0, 100)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'gemm_efficiency.png', dpi=150)
    plt.close()
    print(f"  Saved: gemm_efficiency.png")


def plot_comparison_summary(attention_df: pd.DataFrame, gemm_df: pd.DataFrame, output_dir: Path):
    """Create summary comparison chart."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Attention summary (best throughput per implementation)
    if not attention_df.empty:
        attention_summary = attention_df.groupby('implementation')['throughput_tflops'].max().reset_index()
        sns.barplot(
            data=attention_summary,
            x='implementation',
            y='throughput_tflops',
            ax=axes[0],
            palette='viridis',
        )
        axes[0].set_title('Peak Attention Throughput by Implementation')
        axes[0].set_xlabel('Implementation')
        axes[0].set_ylabel('Throughput (TFLOPS)')
        axes[0].tick_params(axis='x', rotation=15)
    
    # GEMM summary
    if not gemm_df.empty:
        gemm_summary = gemm_df.groupby('implementation')['throughput_tflops'].max().reset_index()
        sns.barplot(
            data=gemm_summary,
            x='implementation',
            y='throughput_tflops',
            ax=axes[1],
            palette='magma',
        )
        axes[1].set_title('Peak GEMM Throughput by Implementation')
        axes[1].set_xlabel('Implementation')
        axes[1].set_ylabel('Throughput (TFLOPS)')
        axes[1].tick_params(axis='x', rotation=15)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'summary_comparison.png', dpi=150)
    plt.close()
    print(f"  Saved: summary_comparison.png")


def main():
    parser = argparse.ArgumentParser(description="Generate benchmark visualizations")
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Directory containing benchmark results",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/plots",
        help="Directory to save plots",
    )
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    set_style()
    
    print("=" * 60)
    print("Generating Benchmark Visualizations")
    print("=" * 60)
    
    # Load attention results
    attention_path = results_dir / "attention" / "attention_results.csv"
    attention_df = pd.DataFrame()
    if attention_path.exists():
        print(f"\nLoading attention results from {attention_path}")
        attention_df = pd.read_csv(attention_path)
        
        print("  Generating attention plots...")
        plot_attention_throughput(attention_df, output_dir)
        plot_attention_memory(attention_df, output_dir)
        plot_attention_latency_heatmap(attention_df, output_dir)
    else:
        print(f"\nNo attention results found at {attention_path}")
    
    # Load GEMM results
    gemm_path = results_dir / "gemm" / "gemm_results.csv"
    gemm_df = pd.DataFrame()
    if gemm_path.exists():
        print(f"\nLoading GEMM results from {gemm_path}")
        gemm_df = pd.read_csv(gemm_path)
        
        print("  Generating GEMM plots...")
        plot_gemm_throughput(gemm_df, output_dir)
        plot_gemm_efficiency(gemm_df, output_dir)
    else:
        print(f"\nNo GEMM results found at {gemm_path}")
    
    # Summary comparison
    if not attention_df.empty or not gemm_df.empty:
        print("\n  Generating summary comparison...")
        plot_comparison_summary(attention_df, gemm_df, output_dir)
    
    print(f"\n✓ All plots saved to {output_dir}/")


if __name__ == "__main__":
    main()
