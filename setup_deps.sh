#!/bin/bash
# Setup script for CUDA-specific dependencies that require special installation

set -e

echo "=== KernelBench Evaluation Setup ==="

# Check CUDA version
echo "Checking CUDA..."
nvcc --version || echo "CUDA not found in PATH"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

# Install flash-attn (requires CUDA)
echo "Installing Flash Attention 2..."
pip install flash-attn --no-build-isolation

# Verify installations
echo "Verifying installations..."
python3 -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python3 -c "import triton; print(f'Triton: {triton.__version__}')"
python3 -c "import flash_attn; print(f'Flash Attention: {flash_attn.__version__}')"

echo "=== Setup Complete ==="
