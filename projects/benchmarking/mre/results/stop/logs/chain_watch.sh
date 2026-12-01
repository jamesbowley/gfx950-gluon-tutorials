#!/bin/bash
# Waits until every GPU has been idle (at most 300 W, no process holding more than 64 MiB) for 10 min,
# then starts chain 9 on GPU A and chains 11 and 12 on HIP 1, each in its own tmux session.
# Start from projects/benchmarking/mre:  tmux new-session -d -s stopwatch "$(pwd)/results/stop/logs/chain_watch.sh"
cd "$(dirname "$0")/../../.."
L=$(pwd)/results/stop/logs
echo "watch start $(date -u +%FT%TZ)" > $L/chain_watch.txt
python3 node_idle.py --gpus all --wait 600 >> $L/chain_watch.txt 2>&1
tmux new-session -d -s stopchain9 "$L/chain9.sh"
tmux new-session -d -s stopchain1112 "$L/chain11.sh; $L/chain12.sh"
echo "launched chains 9, 11, 12 $(date -u +%FT%TZ)" >> $L/chain_watch.txt
