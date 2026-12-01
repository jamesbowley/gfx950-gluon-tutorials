#!/bin/bash
# E1 (which XCD gets each workgroup) and E2 (process, allocation or data) on GPU A (HIP 4), the
# other GPUs idle. About 80 min. Start from projects/benchmarking/mre:
#   tmux new-session -d -s stopchain4 "$(pwd)/results/stop/logs/chain4.sh"
cd "$(dirname "$0")/../../.."
# a ROCR_/CUDA_VISIBLE_DEVICES inherited from the launching shell would hide the GPUs HIP_VISIBLE_DEVICES picks
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/stop/logs
fail() { echo "FAILED: $1 ($(date -u +%T))" > $L/chain4_done.txt; exit 1; }
amd-smi process > $L/amd_smi_before4.txt 2>&1
HIP_VISIBLE_DEVICES=4 python3 stop_xcd.py --procs 6 > $L/xcd4.log 2>&1 || fail "stop_xcd"
HIP_VISIBLE_DEVICES=4 python3 stop_alloc.py --procs 4 > $L/alloc4.log 2>&1 || fail "stop_alloc"
amd-smi process > $L/amd_smi_after4.txt 2>&1
echo "CHAIN4 DONE ($(date -u +%T))" > $L/chain4_done.txt
