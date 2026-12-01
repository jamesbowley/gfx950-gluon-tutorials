#!/bin/bash
# E2b (allocation with fixed data, zeroed inputs as a baseline) on GPU A (HIP 4), started once
# chain4 (E1, E2) has finished. About 75 min. Start from projects/benchmarking/mre:
#   tmux new-session -d -s stopchain5 "$(pwd)/results/stop/logs/chain5.sh"
cd "$(dirname "$0")/../../.."
# a ROCR_/CUDA_VISIBLE_DEVICES inherited from the launching shell would hide the GPUs HIP_VISIBLE_DEVICES picks
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/stop/logs
until [ -f $L/chain4_done.txt ]; do sleep 30; done
grep -q DONE $L/chain4_done.txt || { echo "NOT STARTED: chain4 did not finish ($(date -u +%T))" > $L/chain5_done.txt; exit 1; }
fail() { echo "FAILED: $1 ($(date -u +%T))" > $L/chain5_done.txt; exit 1; }
amd-smi process > $L/amd_smi_before5.txt 2>&1
HIP_VISIBLE_DEVICES=4 python3 stop_alloc_zero.py --procs 1 --kernels gemm_short --scale 0.03 --out /tmp/stop_alloc_zero_test > $L/dry5.log 2>&1 || fail "dry run"
rm -rf /tmp/stop_alloc_zero_test
HIP_VISIBLE_DEVICES=4 python3 stop_alloc_zero.py --procs 4 > $L/alloc_zero5.log 2>&1 || fail "stop_alloc_zero"
amd-smi process > $L/amd_smi_after5.txt 2>&1
echo "CHAIN5 DONE ($(date -u +%T))" > $L/chain5_done.txt
