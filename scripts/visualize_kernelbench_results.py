#!/usr/bin/env python3
"""
Better KernelBench Result Analysis - Focus on Error Patterns
"""
import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
from collections import defaultdict

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11

def load_and_analyze(cuda_path, triton_path):
    """Load and deeply analyze results."""
    with open(cuda_path) as f:
        cuda = json.load(f)
    with open(triton_path) as f:
        triton = json.load(f)
    
    def extract_errors(results, backend_name):
        errors = []
        for pid, samples in results.items():
            s = samples[0]
            if s['compiled'] and not s['correctness']:
                max_diffs = s['metadata'].get('max_difference', [])
                if max_diffs and max_diffs[0] != 'N/A':
                    try:
                        diff = float(max_diffs[0])
                        errors.append({
                            'problem_id': int(pid),
                            'max_diff': diff,
                            'backend': backend_name
                        })
                    except:
                        pass
        return errors
    
    cuda_errors = extract_errors(cuda, 'CUDA')
    triton_errors = extract_errors(triton, 'Triton')
    
    return cuda, triton, cuda_errors, triton_errors

def plot_error_magnitude_distribution(cuda_errors, triton_errors, output_path):
    """Show distribution of error magnitudes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    cuda_diffs = [e['max_diff'] for e in cuda_errors]
    triton_diffs = [e['max_diff'] for e in triton_errors]
    
    # Histogram for CUDA
    ax1.hist(cuda_diffs, bins=30, color='#2E86AB', alpha=0.7, edgecolor='black')
    ax1.axvline(np.median(cuda_diffs), color='red', linestyle='--', linewidth=2, label=f'Median: {np.median(cuda_diffs):.2f}')
    ax1.set_xlabel('Maximum Output Difference', fontweight='bold')
    ax1.set_ylabel('Number of Problems', fontweight='bold')
    ax1.set_title(f'CUDA Error Magnitude Distribution\n({len(cuda_errors)} logic errors)', fontweight='bold')
    ax1.legend()
    ax1.set_yscale('log')
    
    # Histogram for Triton
    ax2.hist(triton_diffs, bins=30, color='#A23B72', alpha=0.7, edgecolor='black')
    ax2.axvline(np.median(triton_diffs), color='red', linestyle='--', linewidth=2, label=f'Median: {np.median(triton_diffs):.2f}')
    ax2.set_xlabel('Maximum Output Difference', fontweight='bold')
    ax2.set_ylabel('Number of Problems', fontweight='bold')
    ax2.set_title(f'Triton Error Magnitude Distribution\n({len(triton_errors)} logic errors)', fontweight='bold')
    ax2.legend()
    ax2.set_yscale('log')
    
    fig.suptitle('KernelBench: Error Magnitude Analysis', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()

def plot_compilation_correctness_scatter(cuda, triton, output_path):
    """Scatter showing compile success vs correctness per problem."""
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Prepare data
    problem_ids = sorted(set(list(cuda.keys()) + list(triton.keys())), key=int)
    
    cuda_data = []
    triton_data = []
    
    for pid in problem_ids:
        pid_int = int(pid)
        
        # CUDA
        if pid in cuda:
            s = cuda[pid][0]
            status = 2 if s['correctness'] else (1 if s['compiled'] else 0)
            cuda_data.append((pid_int, status))
        
        # Triton  
        if pid in triton:
            s = triton[pid][0]
            status = 2 if s['correctness'] else (1 if s['compiled'] else 0)
            triton_data.append((pid_int, status))
    
    # Plot
    cuda_x, cuda_y = zip(*cuda_data) if cuda_data else ([], [])
    triton_x, triton_y = zip(*triton_data) if triton_data else ([], [])
    
    ax.scatter(cuda_x, [y + 0.05 for y in cuda_y], alpha=0.6, s=100, c='#2E86AB', label='CUDA', marker='o')
    ax.scatter(triton_x, [y - 0.05 for y in triton_y], alpha=0.6, s=100, c='#A23B72', label='Triton', marker='^')
    
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(['Compile Failed', 'Compiled\n(Incorrect)', 'Correct'], fontweight='bold')
    ax.set_xlabel('Problem ID', fontsize=13, fontweight='bold')
    ax.set_ylabel('Status', fontsize=13, fontweight='bold')
    ax.set_title('Per-Problem Success Status: CUDA vs Triton', fontsize=15, fontweight='bold', pad=20)
    ax.legend(fontsize=12, loc='lower right')
    ax.grid(axis='y', alpha=0.3)
    ax.set_xlim(0, 101)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()

def plot_problem_difficulty_heatmap(cuda, triton,output_path):
    """Heatmap showing which problems are hardest."""
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Create difficulty matrix (10x10 grid of problems 1-100)
    difficulty_matrix = np.zeros((10, 10))
    
    for i in range(10):
        for j in range(10):
            pid = str(i * 10 + j + 1)
            if pid == '101':
                continue
            
            cuda_correct = cuda.get(pid, [{}])[0].get('correctness', False) if pid in cuda else False
            triton_correct = triton.get(pid, [{}])[0].get('correctness', False) if pid in triton else False
            
            # Score: 2 = both correct, 1 = one correct, 0 = both wrong
            score = (1 if cuda_correct else 0) + (1 if triton_correct else 0)
            difficulty_matrix[i, j] = score
    
    # Plot heatmap
    sns.heatmap(difficulty_matrix, annot=False, cmap='RdYlGn', vmin=0, vmax=2, 
                cbar_kws={'label': 'Success Count', 'ticks': [0, 1, 2]},
                linewidths=0.5, linecolor='gray', ax=ax)
    
    ax.set_xlabel('Problem ID (ones digit)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Problem ID (tens digit)', fontsize=13, fontweight='bold')
    ax.set_title('Problem Difficulty Heatmap\nGreen = Both backends correct, Yellow = One correct, Red = Both wrong',
                 fontsize=14, fontweight='bold', pad=20)
    
    # Add grid labels
    ax.set_xticklabels(range(10), rotation=0)
    ax.set_yticklabels(range(0, 100, 10), rotation=0)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()

def main():
    results_dir = Path('results/kernelbench')
    
    cuda, triton, cuda_errors, triton_errors = load_and_analyze(
        results_dir / 'cuda_eval_results.json',
        results_dir / 'triton_eval_results_fixed.json'
    )
    
    viz_dir = results_dir / 'visualizations'
    viz_dir.mkdir(exist_ok=True)
    
    # Generate improved plots
    plot_error_magnitude_distribution(cuda_errors, triton_errors,
                                     viz_dir / 'error_magnitude_distribution.png')
    
    plot_compilation_correctness_scatter(cuda, triton,
                                        viz_dir / 'compilation_correctness_scatter.png')
    
    plot_problem_difficulty_heatmap(cuda, triton,
                                   viz_dir / 'problem_difficulty_heatmap.png')
    
    print("\n✅ Generated 3 improved visualizations")
    print(f"CUDA: {len(cuda_errors)} errors, median diff: {np.median([e['max_diff'] for e in cuda_errors]):.2f}")
    print(f"Triton: {len(triton_errors)} errors, median diff: {np.median([e['max_diff'] for e in triton_errors]):.2f}")

if __name__ == '__main__':
    main()
