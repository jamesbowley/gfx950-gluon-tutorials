#!/bin/bash
# Blog sweep, phase B: part-to-part on all 8 GPUs at once (blog_parts.py), with the node loggers.
# Start from projects/benchmarking/mre:  tmux new-session -d -s blogB "$(pwd)/results/blog/logs/chain_parts.sh"
cd "$(dirname "$0")/../../.."
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/blog/logs
T=$L/chainB_times.txt
ALL=0000:05:00.0,0000:15:00.0,0000:65:00.0,0000:75:00.0,0000:85:00.0,0000:95:00.0,0000:e5:00.0,0000:f5:00.0
python3 blog_common.py --idle $ALL --free-gb 20 > $L/check_parts.txt 2>&1 || { echo "FAILED: $(cat $L/check_parts.txt)" > $L/chainB_done.txt; exit 1; }
python3 gpu_thermal_log.py --out results/blog/node/thermal_parts > $L/thermal_parts.log 2>&1 &
TH=$!
python3 node_watch.py --out results/blog/node/watch_parts > $L/watch_parts.log 2>&1 &
NW=$!
trap 'kill -INT $TH $NW 2>/dev/null; wait $TH $NW' EXIT
echo "parts start $(date -u +%FT%TZ)" >> $T
python3 blog_parts.py --gpus 0,1,2,3,4,5,6,7 > $L/parts.log 2>&1
echo "parts end $(date -u +%FT%TZ) rc $?" >> $T
echo "CHAIN B DONE ($(date -u +%T))" > $L/chainB_done.txt
