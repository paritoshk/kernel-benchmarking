#!/bin/bash
# Sync local code to H100 remote

set -e

H100_HOST="${H100_HOST:-your-ssh-alias}"  # Configure your SSH alias
LOCAL_DIR="${LOCAL_DIR:-$(pwd)}"
REMOTE_DIR="~/kernelbench-workspace/custom-benchmarks"

echo "Syncing local → remote..."

rsync -avz --progress \
    --exclude='.git' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='results/' \
    --exclude='venv/' \
    --exclude='uv.lock' \
    --exclude='.claude/' \
    "$LOCAL_DIR/" \
    "$H100_HOST:$REMOTE_DIR/"

echo "✓ Synced to $H100_HOST:$REMOTE_DIR"

# Also sync problem definitions if they exist
if [ -d "$LOCAL_DIR/kernelbench_problems" ]; then
    echo "Syncing problem definitions..."
    rsync -avz \
        "$LOCAL_DIR/kernelbench_problems/" \
        "$H100_HOST:~/kernelbench-workspace/KernelBench/data/level_4/"
    echo "✓ Problem definitions synced"
fi
