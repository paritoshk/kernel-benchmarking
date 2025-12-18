#!/bin/bash
# Cleanup script: Keep only eval results and configs, remove individual kernel files

echo "Cleaning up kernel files..."
echo "Before: $(du -sh results/kernelbench/level4_runs/)"

# Keep eval_results.json and generation_config.yaml, remove kernel files
find results/kernelbench/level4_runs/ -name "*_kernel.py" -delete

echo "After: $(du -sh results/kernelbench/level4_runs/)"
echo "Removed all individual kernel .py files"
echo "Kept: eval_results.json, generation_config.yaml, and KERNELBENCH_SUMMARY.md"
