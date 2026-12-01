#!/bin/bash
# 900 s plateau runs from a cold start: gemm_pb, gemm_short_pb, skinny64_nt, read64, 2 each, seed 0,
# GPU A (HIP 4). About 2.3 h. Start from projects/benchmarking/mre:
#   tmux new-session -d -s stopchain7 "$(pwd)/results/stop/logs/chain7.sh"
cd "$(dirname "$0")/../../.."
# a ROCR_/CUDA_VISIBLE_DEVICES inherited from the launching shell would hide the GPUs HIP_VISIBLE_DEVICES picks
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/stop/logs
amd-smi process > $L/amd_smi_before7.txt 2>&1
HIP_VISIBLE_DEVICES=4 python3 stop_long.py --reps 2 --seconds 900 --seed 0 --kernels gemm_pb,gemm_short_pb,skinny64_nt,read64 \
  --out results/stop/long900 > $L/long900.log 2>&1 || { echo "FAILED ($(date -u +%T))" > $L/chain7_done.txt; exit 1; }
amd-smi process > $L/amd_smi_after7.txt 2>&1
echo "CHAIN7 DONE ($(date -u +%T))" > $L/chain7_done.txt
