#!/bin/bash
# Run parallel LLM generation experiments on H100

set -e

H100_HOST="lambda-kernelbench"

echo "=========================================="
echo "Parallel KernelBench Experiments"
echo "=========================================="

# Run all experiments in parallel on remote
ssh $H100_HOST << 'ENDSSH'
set -e

cd ~/kernelbench-workspace/KernelBench

# Create experiment tracking
mkdir -p experiments
EXPERIMENT_ID="exp_$(date +%Y%m%d_%H%M%S)"
echo "Experiment ID: $EXPERIMENT_ID"

# Define models and problems
MODELS=("gpt-4-turbo" "claude-opus-4" "claude-sonnet-3.5")
PROBLEMS=(1 2 3 4 5)

echo ""
echo "Launching parallel generation jobs..."

# Function to run single experiment
run_experiment() {
    local model=$1
    local problem=$2
    local run_name="${EXPERIMENT_ID}_${model}_p${problem}"

    echo "Starting: $run_name"

    python scripts/generate_samples.py \
        run_name="$run_name" \
        dataset_src=local \
        level=4 \
        problem_id=$problem \
        backend=triton \
        model="$model" \
        num_samples=3 \
        gpu_arch=h100 \
        2>&1 | tee "experiments/${run_name}.log" &

    echo "  → PID: $!"
}

# Launch all combinations in parallel
for model in "${MODELS[@]}"; do
    for problem in "${PROBLEMS[@]}"; do
        run_experiment "$model" "$problem"
        sleep 2  # Stagger API calls
    done
done

echo ""
echo "Waiting for all generation jobs..."
wait

echo "✓ All generations complete"

echo ""
echo "Starting evaluation jobs..."

# Evaluate all generated solutions
for model in "${MODELS[@]}"; do
    for problem in "${PROBLEMS[@]}"; do
        run_name="${EXPERIMENT_ID}_${model}_p${problem}"

        echo "Evaluating: $run_name"

        python scripts/eval_from_generations.py \
            run_name="$run_name" \
            dataset_src=local \
            level=4 \
            num_gpu_devices=1 \
            timeout=300 \
            device=cuda:0 \
            2>&1 | tee -a "experiments/${run_name}_eval.log"
    done
done

echo ""
echo "Computing metrics..."

# Compute fast_p for each model
for model in "${MODELS[@]}"; do
    echo "Analyzing: $model"

    python scripts/benchmark_eval_analysis.py \
        run_name="${EXPERIMENT_ID}_${model}_*" \
        level=4 \
        hardware=h100 \
        baseline=baseline_time_torch \
        output_dir="results/${EXPERIMENT_ID}/${model}/"
done

echo ""
echo "============================================"
echo "✓ All experiments complete!"
echo "Results: ~/kernelbench-workspace/KernelBench/results/$EXPERIMENT_ID/"
echo "============================================"
echo ""
echo "Summary:"
find results/$EXPERIMENT_ID -name "*.json" -exec echo "  {}" \;

ENDSSH

echo ""
echo "✓ Remote experiments complete"
echo "Run: bash scripts/sync_from_remote.sh to download results"
