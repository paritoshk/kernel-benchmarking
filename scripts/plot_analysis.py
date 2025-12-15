#!/usr/bin/env python3
"""
SAE-inspired visualization for kernel analysis.

Generates Pareto frontier plots, sparsity histograms, and scaling heatmaps
using methodologies inspired by Sparse Autoencoder research.
"""

import argparse
from pathlib import Path

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from benchmarks.analysis import (
    find_pareto_optimal,
)


def set_style():
    """Set consistent plot styling matching SAE paper aesthetics."""
    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams["figure.figsize"] = (12, 8)
    plt.rcParams["font.size"] = 11
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 12
    plt.rcParams["legend.fontsize"] = 10
    # Use a clean, paper-like style
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def plot_pareto_frontier(
    df: pd.DataFrame,
    output_path: Path,
    obj1_col: str = "throughput_tflops",
    obj2_col: str = "memory_allocated_gb",
    maximize_obj1: bool = True,
    minimize_obj2: bool = True,
):
    """
    Plot Pareto frontier for throughput-memory trade-off.

    Inspired by SAE L0 vs MSE Pareto plots (OpenAI SAE Paper Fig. 2a).
    Shows which implementations are Pareto-optimal.
    """
    fig, ax = plt.subplots(figsize=(12, 8))

    # Prepare data
    results = df.to_dict("records")
    results = find_pareto_optimal(
        results,
        obj1_key=obj1_col,
        obj2_key=obj2_col,
        maximize_obj1=maximize_obj1,
        minimize_obj2=minimize_obj2,
    )

    # Separate Pareto-optimal and dominated points
    pareto_df = pd.DataFrame([r for r in results if r.get("pareto_optimal")])
    dominated_df = pd.DataFrame([r for r in results if not r.get("pareto_optimal")])

    # Color by implementation
    implementations = df["implementation"].unique()
    colors = sns.color_palette("husl", len(implementations))
    impl_colors = dict(zip(implementations, colors))

    # Plot dominated points (hollow markers)
    if not dominated_df.empty:
        for impl in implementations:
            impl_data = dominated_df[dominated_df["implementation"] == impl]
            if not impl_data.empty:
                ax.scatter(
                    impl_data[obj1_col],
                    impl_data[obj2_col],
                    c=[impl_colors[impl]],
                    marker="o",
                    s=80,
                    alpha=0.4,
                    edgecolors="white",
                    linewidths=1,
                )

    # Plot Pareto-optimal points (filled markers with stars)
    if not pareto_df.empty:
        for impl in implementations:
            impl_data = pareto_df[pareto_df["implementation"] == impl]
            if not impl_data.empty:
                ax.scatter(
                    impl_data[obj1_col],
                    impl_data[obj2_col],
                    c=[impl_colors[impl]],
                    marker="*",
                    s=300,
                    edgecolors="black",
                    linewidths=1.5,
                    label=f"{impl} (Pareto)",
                    zorder=10,
                )

        # Draw Pareto frontier line
        frontier = pareto_df.sort_values(obj1_col)
        ax.plot(
            frontier[obj1_col],
            frontier[obj2_col],
            "k--",
            alpha=0.5,
            linewidth=2,
            label="Pareto Frontier",
            zorder=5,
        )

    # Labels
    ax.set_xlabel("Throughput (TFLOPS) →", fontsize=12)
    ax.set_ylabel("Memory (GB) ↓", fontsize=12)
    ax.set_title(
        "Kernel Performance Pareto Frontier\n(inspired by SAE L0 vs MSE analysis)",
        fontsize=14,
    )

    # Legend
    legend_elements = [
        Patch(facecolor=impl_colors[impl], label=impl) for impl in implementations
    ]
    legend_elements.append(
        plt.Line2D(
            [0],
            [0],
            marker="*",
            color="w",
            markerfacecolor="gray",
            markersize=15,
            label="Pareto Optimal",
        )
    )
    ax.legend(handles=legend_elements, loc="upper right")

    # Annotation
    ax.annotate(
        "Better →",
        xy=(0.95, 0.02),
        xycoords="axes fraction",
        fontsize=10,
        color="green",
        ha="right",
    )
    ax.annotate(
        "← Worse (higher memory)",
        xy=(0.02, 0.98),
        xycoords="axes fraction",
        fontsize=10,
        color="red",
        ha="left",
        va="top",
    )

    plt.tight_layout()
    plt.savefig(output_path / "pareto_frontier.png", dpi=150)
    plt.close()
    print("  Saved: pareto_frontier.png")


def plot_scaling_heatmap(
    df: pd.DataFrame,
    output_path: Path,
    metric_col: str = "throughput_tflops",
    x_col: str = "config_seq_len",
    y_col: str = "config_batch_size",
):
    """
    Plot joint scaling heatmap.

    Inspired by SAE joint scaling law heatmaps (n x k grids).
    Shows performance across configuration dimensions.
    """
    implementations = df["implementation"].unique()
    n_impl = len(implementations)

    fig, axes = plt.subplots(1, n_impl, figsize=(6 * n_impl, 5))
    if n_impl == 1:
        axes = [axes]

    for ax, impl in zip(axes, implementations):
        impl_df = df[df["implementation"] == impl]

        # Pivot for heatmap
        try:
            pivot = impl_df.pivot_table(
                values=metric_col,
                index=y_col,
                columns=x_col,
                aggfunc="mean",
            )

            sns.heatmap(
                pivot,
                annot=True,
                fmt=".1f",
                cmap="viridis",
                ax=ax,
                cbar_kws={"label": "TFLOPS"},
            )

            ax.set_title(f"{impl}")
            ax.set_xlabel("Sequence Length")
            ax.set_ylabel("Batch Size")
        except Exception as e:
            ax.text(0.5, 0.5, f"No data\n{e}", ha="center", va="center")
            ax.set_title(f"{impl}")

    fig.suptitle(
        "Joint Scaling Heatmap\n(inspired by SAE n×k scaling analysis)",
        fontsize=14,
    )
    plt.tight_layout()
    plt.savefig(output_path / "scaling_heatmap.png", dpi=150)
    plt.close()
    print("  Saved: scaling_heatmap.png")


def plot_efficiency_distribution(
    df: pd.DataFrame,
    output_path: Path,
    metric_col: str = "throughput_tflops",
    peak_tflops: float = 989.4,  # H100 FP16 peak
):
    """
    Plot efficiency distribution histogram.

    Inspired by SAE L0 distribution plots showing sparsity patterns.
    Shows distribution of hardware utilization efficiency.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    # Calculate efficiency
    df = df.copy()
    df["efficiency_pct"] = 100 * df[metric_col] / peak_tflops

    # Plot histogram for each implementation
    implementations = df["implementation"].unique()

    for impl in implementations:
        impl_data = df[df["implementation"] == impl]["efficiency_pct"]
        ax.hist(
            impl_data,
            bins=20,
            alpha=0.6,
            label=impl,
            edgecolor="black",
        )

    ax.axvline(
        x=50, color="red", linestyle="--", alpha=0.7, label="50% efficiency threshold"
    )

    ax.set_xlabel("Efficiency (% of H100 Peak)")
    ax.set_ylabel("Frequency")
    ax.set_title(
        "Hardware Efficiency Distribution\n"
        "(inspired by SAE activation sparsity analysis)",
        fontsize=14,
    )
    ax.legend()
    ax.set_xlim(0, 100)

    plt.tight_layout()
    plt.savefig(output_path / "efficiency_distribution.png", dpi=150)
    plt.close()
    print("  Saved: efficiency_distribution.png")


def plot_speedup_comparison(
    df: pd.DataFrame,
    output_path: Path,
    baseline: str = "standard_pytorch",
):
    """
    Plot speedup comparison bar chart.

    Shows relative performance improvement over baseline.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    # Calculate speedup relative to baseline
    baseline_df = df[df["implementation"] == baseline]

    if baseline_df.empty:
        # Use first implementation as baseline
        baseline = df["implementation"].iloc[0]
        baseline_df = df[df["implementation"] == baseline]

    speedup_data = []
    for _, row in df.iterrows():
        config_name = row.get("config_name", "")
        baseline_row = baseline_df[baseline_df.get("config_name", "") == config_name]

        if not baseline_row.empty:
            baseline_throughput = baseline_row["throughput_tflops"].values[0]
            if baseline_throughput > 0:
                speedup = row["throughput_tflops"] / baseline_throughput
                speedup_data.append(
                    {
                        "implementation": row["implementation"],
                        "config": config_name[:20],  # Truncate
                        "speedup": speedup,
                    }
                )

    if speedup_data:
        speedup_df = pd.DataFrame(speedup_data)

        # Get mean speedup per implementation
        mean_speedup = (
            speedup_df.groupby("implementation")["speedup"].mean().reset_index()
        )

        colors = sns.color_palette("viridis", len(mean_speedup))
        bars = ax.bar(
            mean_speedup["implementation"],
            mean_speedup["speedup"],
            color=colors,
            edgecolor="black",
        )

        # Add reference line at 1.0
        ax.axhline(y=1.0, color="red", linestyle="--", alpha=0.7)

        # Add value labels
        for bar, val in zip(bars, mean_speedup["speedup"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.1,
                f"{val:.2f}x",
                ha="center",
                fontsize=11,
            )

        ax.set_xlabel("Implementation")
        ax.set_ylabel(f"Speedup vs {baseline}")
        ax.set_title("Mean Speedup Comparison")
        ax.tick_params(axis="x", rotation=15)

    plt.tight_layout()
    plt.savefig(output_path / "speedup_comparison.png", dpi=150)
    plt.close()
    print("  Saved: speedup_comparison.png")


def main():
    parser = argparse.ArgumentParser(
        description="Generate SAE-inspired kernel analysis visualizations"
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Directory containing benchmark results",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/analysis",
        help="Directory to save analysis plots",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    set_style()

    print("=" * 60)
    print("SAE-Inspired Kernel Analysis Visualizations")
    print("=" * 60)

    # Load attention results
    attention_path = results_dir / "attention" / "attention_results.csv"
    if attention_path.exists():
        print(f"\nLoading attention results from {attention_path}")
        attention_df = pd.read_csv(attention_path)

        print("  Generating attention analysis plots...")
        plot_pareto_frontier(attention_df, output_dir)
        plot_scaling_heatmap(attention_df, output_dir)
        plot_efficiency_distribution(attention_df, output_dir)
        plot_speedup_comparison(attention_df, output_dir)
    else:
        print(f"\nNo attention results at {attention_path}")

    # Load GEMM results
    gemm_path = results_dir / "gemm" / "gemm_results.csv"
    if gemm_path.exists():
        print(f"\nLoading GEMM results from {gemm_path}")
        gemm_df = pd.read_csv(gemm_path)

        # Rename columns for plot compatibility
        if "config_M" in gemm_df.columns:
            gemm_df["config_seq_len"] = gemm_df["config_M"]
            gemm_df["config_batch_size"] = gemm_df.get("config_batch", 1)

        print("  Generating GEMM analysis plots...")
        plot_pareto_frontier(
            gemm_df,
            output_dir,
            obj1_col="throughput_tflops",
            obj2_col="memory_allocated_gb",
        )
    else:
        print(f"\nNo GEMM results at {gemm_path}")

    print(f"\n✓ Analysis plots saved to {output_dir}/")


if __name__ == "__main__":
    main()
