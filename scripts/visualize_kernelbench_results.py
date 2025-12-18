#!/usr/bin/env python3
"""
Visualize KernelBench evaluation results for CUDA and Triton backends.
"""
import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11

def load_results(json_path):
    """Load evaluation results from JSON file."""
    with open(json_path) as f:
        data = json.load(f)
    return data

def analyze_results(results):
    """Analyze results and compute statistics."""
    stats = {
        'total': len(results),
        'compiled': 0,
        'correct': 0,
        'compile_fail': 0,
        'incorrect': 0,
        'problems': []
    }
    
    for problem_id, samples in results.items():
        sample = samples[0]  # First sample
        compiled = sample.get('compiled', False)
        correct = sample.get('correctness', False)
        
        stats['problems'].append({
            'id': int(problem_id),
            'compiled': compiled,
            'correct': correct
        })
        
        if compiled:
            stats['compiled'] += 1
            if correct:
                stats['correct'] += 1
            else:
                stats['incorrect'] += 1
        else:
            stats['compile_fail'] += 1
    
    # Sort by problem ID
    stats['problems'] = sorted(stats['problems'], key=lambda x: x['id'])
    
    return stats

def plot_summary_comparison(cuda_stats, triton_stats, output_path):
    """Create summary bar chart comparing CUDA and Triton."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    categories = ['Total\nProblems', 'Compiled', 'Correct', 'Compile\nFailed', 'Logic\nErrors']
    cuda_values = [
        cuda_stats['total'],
        cuda_stats['compiled'],
        cuda_stats['correct'],
        cuda_stats['compile_fail'],
        cuda_stats['incorrect']
    ]
    triton_values = [
        triton_stats['total'],
        triton_stats['compiled'],
        triton_stats['correct'],
        triton_stats['compile_fail'],
        triton_stats['incorrect']
    ]
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, cuda_values, width, label='CUDA', color='#2E86AB', alpha=0.8)
    bars2 = ax.bar(x + width/2, triton_values, width, label='Triton', color='#A23B72', alpha=0.8)
    
    ax.set_xlabel('Metrics', fontsize=13, fontweight='bold')
    ax.set_ylabel('Count', fontsize=13, fontweight='bold')
    ax.set_title('KernelBench Level 1: CUDA vs Triton Backend\nClaude Sonnet 4 Generated Kernels', 
                 fontsize=15, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend(fontsize=12)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()

def plot_success_rates(cuda_stats, triton_stats, output_path):
    """Create pie charts showing success rates."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # CUDA pie chart
    cuda_labels = [
        f'Correct\n({cuda_stats["correct"]})',
        f'Logic Errors\n({cuda_stats["incorrect"]})',
        f'Compile Failed\n({cuda_stats["compile_fail"]})'
    ]
    cuda_sizes = [cuda_stats['correct'], cuda_stats['incorrect'], cuda_stats['compile_fail']]
    cuda_colors = ['#06D6A0', '#FFD166', '#EF476F']
    
    ax1.pie(cuda_sizes, labels=cuda_labels, colors=cuda_colors, autopct='%1.1f%%',
            startangle=90, textprops={'fontsize': 11, 'fontweight': 'bold'})
    ax1.set_title(f'CUDA Backend\n({cuda_stats["total"]} problems)', 
                  fontsize=14, fontweight='bold', pad=15)
    
    # Triton pie chart
    triton_labels = [
        f'Correct\n({triton_stats["correct"]})',
        f'Logic Errors\n({triton_stats["incorrect"]})',
        f'Compile Failed\n({triton_stats["compile_fail"]})'
    ]
    triton_sizes = [triton_stats['correct'], triton_stats['incorrect'], triton_stats['compile_fail']]
    
    ax2.pie(triton_sizes, labels=triton_labels, colors=cuda_colors, autopct='%1.1f%%',
            startangle=90, textprops={'fontsize': 11, 'fontweight': 'bold'})
    ax2.set_title(f'Triton Backend\n({triton_stats["total"]} problems)', 
                  fontsize=14, fontweight='bold', pad=15)
    
    fig.suptitle('KernelBench Results: Success Rate Distribution', 
                 fontsize=16, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()

def plot_problem_breakdown(cuda_stats, triton_stats, output_path):
    """Create stacked bar chart showing problem-by-problem results."""
    fig, ax = plt.subplots(figsize=(16, 8))
    
    # Get problem IDs
    problem_ids = [p['id'] for p in cuda_stats['problems']]
    
    # Create status arrays (2 = correct, 1 = compiled but incorrect, 0 = compile failed)
    cuda_status = []
    triton_status = []
    
    for cuda_p, triton_p in zip(cuda_stats['problems'], triton_stats['problems']):
        if cuda_p['correct']:
            cuda_status.append(2)
        elif cuda_p['compiled']:
            cuda_status.append(1)
        else:
            cuda_status.append(0)
            
        if triton_p['correct']:
            triton_status.append(2)
        elif triton_p['compiled']:
            triton_status.append(1)
        else:
            triton_status.append(0)
    
    x = np.arange(len(problem_ids))
    width = 0.4
    
    colors = {0: '#EF476F', 1: '#FFD166', 2: '#06D6A0'}
    
    # Plot CUDA
    for status_val, color in colors.items():
        cuda_mask = [1 if s == status_val else 0 for s in cuda_status]
        ax.bar(x - width/2, cuda_mask, width, color=color, alpha=0.7, 
               label=f'CUDA - {"Correct" if status_val==2 else "Incorrect" if status_val==1 else "Failed"}')
    
    # Plot Triton
    for status_val, color in colors.items():
        triton_mask = [1 if s == status_val else 0 for s in triton_status]
        ax.bar(x + width/2, triton_mask, width, color=color, alpha=0.7,
               label=f'Triton - {"Correct" if status_val==2 else "Incorrect" if status_val==1 else "Failed"}',
               hatch='//' if status_val in colors else None)
    
    ax.set_xlabel('Problem ID', fontsize=13, fontweight='bold')
    ax.set_ylabel('Status', fontsize=13, fontweight='bold')
    ax.set_title('Problem-by-Problem Comparison: CUDA vs Triton', 
                 fontsize=15, fontweight='bold', pad=20)
    ax.set_xticks(x[::5])  # Show every 5th problem
    ax.set_xticklabels(problem_ids[::5])
    ax.set_ylim(0, 1.2)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()

def main():
    # Load results
    results_dir = Path('results/kernelbench')
    cuda_results = load_results(results_dir / 'cuda_eval_results.json')
    triton_results = load_results(results_dir / 'triton_eval_results_fixed.json')
    
    # Analyze
    cuda_stats = analyze_results(cuda_results)
    triton_stats = analyze_results(triton_results)
    
    # Create output directory
    viz_dir = results_dir / 'visualizations'
    viz_dir.mkdir(exist_ok=True)
    
    # Generate plots
    plot_summary_comparison(cuda_stats, triton_stats, 
                           viz_dir / 'kernelbench_summary_comparison.png')
    
    plot_success_rates(cuda_stats, triton_stats,
                      viz_dir / 'kernelbench_success_rates.png')
    
    plot_problem_breakdown(cuda_stats, triton_stats,
                          viz_dir / 'kernelbench_problem_breakdown.png')
    
    # Print summary
    print("\n=== CUDA Backend ===")
    print(f"Total: {cuda_stats['total']}")
    print(f"Compiled: {cuda_stats['compiled']} ({100*cuda_stats['compiled']//cuda_stats['total']}%)")
    print(f"Correct: {cuda_stats['correct']} ({100*cuda_stats['correct']//cuda_stats['total']}%)")
    
    print("\n=== Triton Backend ===")
    print(f"Total: {triton_stats['total']}")
    print(f"Compiled: {triton_stats['compiled']} ({100*triton_stats['compiled']//triton_stats['total']}%)")
    print(f"Correct: {triton_stats['correct']} ({100*triton_stats['correct']//triton_stats['total']}%)")

if __name__ == '__main__':
    main()
