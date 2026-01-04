#!/bin/bash
# Sync results from H100 remote to local

set -e

H100_HOST="${H100_HOST:-your-ssh-alias}"  # Configure your SSH alias
LOCAL_DIR="${LOCAL_DIR:-$(pwd)}"
REMOTE_DIR="~/kernelbench-workspace"

echo "Syncing remote → local..."

# Sync KernelBench results
rsync -avz --progress \
    "$H100_HOST:$REMOTE_DIR/KernelBench/results/" \
    "$LOCAL_DIR/results/kernelbench/"

# Sync KernelBench generations
rsync -avz --progress \
    "$H100_HOST:$REMOTE_DIR/KernelBench/generations/" \
    "$LOCAL_DIR/results/generations/"

# Sync custom benchmark results
rsync -avz --progress \
    "$H100_HOST:$REMOTE_DIR/custom-benchmarks/results/" \
    "$LOCAL_DIR/results/"

echo "✓ Results synced to $LOCAL_DIR/results/"
echo ""
echo "Files downloaded:"
ls -lh "$LOCAL_DIR/results/"
