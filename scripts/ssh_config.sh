#!/bin/bash
# SSH Configuration for H100 Remote

export H100_HOST="${H100_HOST:-your-ssh-alias}"  # Configure your SSH alias or user@host
export H100_REMOTE_DIR="${H100_REMOTE_DIR:-~/kernelbench-workspace}"
export LOCAL_DIR="${LOCAL_DIR:-$(pwd)}"

# SSH options
export SSH_OPTS="-o StrictHostKeyChecking=no -o ConnectTimeout=10"

# Helper functions
ssh_exec() {
    ssh $SSH_OPTS $H100_HOST "$@"
}

ssh_sync_to_remote() {
    rsync -avz --exclude='.git' --exclude='__pycache__' \
        --exclude='*.pyc' --exclude='results/' --exclude='venv/' \
        -e "ssh $SSH_OPTS" \
        "$LOCAL_DIR/" "$H100_HOST:$H100_REMOTE_DIR/"
}

ssh_sync_from_remote() {
    rsync -avz \
        -e "ssh $SSH_OPTS" \
        "$H100_HOST:$H100_REMOTE_DIR/results/" \
        "$LOCAL_DIR/results/"
}

echo "SSH config loaded. Functions available:"
echo "  ssh_exec <command>       - Execute command on H100"
echo "  ssh_sync_to_remote       - Sync local → remote"
echo "  ssh_sync_from_remote     - Sync results remote → local"