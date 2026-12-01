#!/bin/bash
# E4: ring size against the allocation effect, GPU A (HIP 4). About 30 min. Start from projects/benchmarking/mre:
#   tmux new-session -d -s stopchain6 "$(pwd)/results/stop/logs/chain6.sh"
cd "$(dirname "$0")/../../.."
# a ROCR_/CUDA_VISIBLE_DEVICES inherited from the launching shell would hide the GPUs HIP_VISIBLE_DEVICES picks
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/stop/logs
amd-smi process > $L/amd_smi_before6.txt 2>&1
HIP_VISIBLE_DEVICES=4 python3 stop_ringsize.py --procs 2 > $L/ringsize6.log 2>&1 || { echo "FAILED ($(date -u +%T))" > $L/chain6_done.txt; exit 1; }
amd-smi process > $L/amd_smi_after6.txt 2>&1
echo "CHAIN6 DONE ($(date -u +%T))" > $L/chain6_done.txt
