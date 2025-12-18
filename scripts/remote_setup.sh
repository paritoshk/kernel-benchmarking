#!/bin/bash
# Setup KernelBench on H100 remote machine
# Run this: bash scripts/remote_setup.sh

set -e

H100_HOST="lambda-kernelbench"
REMOTE_DIR="~/kernelbench-workspace"

echo "==================================="
echo "KernelBench H100 Remote Setup"
echo "==================================="

# Create remote workspace
ssh $H100_HOST "mkdir -p $REMOTE_DIR && cd $REMOTE_DIR && pwd"

# Install base dependencies
ssh $H100_HOST << 'ENDSSH'
set -e

echo "Step 1: Check GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

echo ""
echo "Step 2: Clone KernelBench"
cd ~/kernelbench-workspace
if [ ! -d "KernelBench" ]; then
    git clone https://github.com/ScalingIntelligence/KernelBench.git
    echo "✓ Cloned KernelBench"
else
    echo "✓ KernelBench exists, pulling latest"
    cd KernelBench && git pull && cd ..
fi

echo ""
echo "Step 3: Install dependencies"
cd KernelBench
pip install -e . --quiet
pip install openai anthropic huggingface_hub --quiet
echo "✓ Installed Python packages"

echo ""
echo "Step 4: Check API keys"
if [ -n "$OPENAI_API_KEY" ]; then
    echo "✓ OPENAI_API_KEY set (${#OPENAI_API_KEY} chars)"
else
    echo "⚠️  OPENAI_API_KEY not set - add to ~/.bashrc"
fi

if [ -n "$ANTHROPIC_API_KEY" ]; then
    echo "✓ ANTHROPIC_API_KEY set (${#ANTHROPIC_API_KEY} chars)"
else
    echo "⚠️  ANTHROPIC_API_KEY not set - add to ~/.bashrc"
fi

echo ""
echo "Step 5: Download baseline dataset"
cd ~/kernelbench-workspace/KernelBench
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    'ScalingIntelligence/KernelBench',
    repo_type='dataset',
    local_dir='./data',
    ignore_patterns=['*.git*']
)
print('✓ Dataset downloaded')
"

echo ""
echo "Step 6: Test basic functionality"
python scripts/generate_and_eval_single_sample.py \
    dataset_src=huggingface level=1 problem_id=1 \
    backend=triton gpu_arch=h100 \
    || echo "⚠️  Test failed - check setup"

echo ""
echo "============================================"
echo "✓ Setup complete!"
echo "Remote workspace: ~/kernelbench-workspace"
echo "============================================"
ENDSSH

echo ""
echo "Next steps:"
echo "1. Set API keys: ssh $H100_HOST 'echo export OPENAI_API_KEY=sk-... >> ~/.bashrc'"
echo "2. Sync custom code: bash scripts/sync_to_remote.sh"
echo "3. Run experiments: bash scripts/run_parallel_experiments.sh"