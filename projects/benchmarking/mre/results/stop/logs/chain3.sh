#!/bin/bash
# Follow-up after the change of set rule to max(8, ceil(512 MiB / D) + 1) with a 512 MiB flush.
# 1. Phase 0 and phase 1 for the kernels the rule changes (gemm_short, gemm_lp, read64) and the two
#    new ones (gemm_short_pb, skinny64_nt), one GPU at a time: HIP 4 (GPU A), then HIP 6 (GPU B).
# 2. Consistency: 4 GPUs at once, interleaved over the two sockets: HIP 3, 0, 7, 4.
# About 4.2 h. Start from projects/benchmarking/mre:
#   tmux new-session -d -s stopchain3 "$(pwd)/results/stop/logs/chain3.sh"
cd "$(dirname "$0")/../../.."
# a ROCR_/CUDA_VISIBLE_DEVICES inherited from the launching shell would hide the GPUs HIP_VISIBLE_DEVICES picks
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/stop/logs
K=gemm_short,gemm_lp,read64,gemm_short_pb,skinny64_nt
fail() { echo "FAILED: $1 ($(date -u +%T))" > $L/chain3_done.txt; exit 1; }
amd-smi process > $L/amd_smi_before3.txt 2>&1

HIP_VISIBLE_DEVICES=4 python3 stop_long.py --reps 1 --kernels $K --seconds 10 --out /tmp/stop_long_test3 > $L/dry3_long.log 2>&1 || fail "dry run stop_long"
HIP_VISIBLE_DEVICES=4 python3 stop_consistency.py --procs 1 --kernels gemm_pb,read64 --scale 0.05 --out /tmp/stop_cons_test3 > $L/dry3_consistency.log 2>&1 || fail "dry run stop_consistency"
python3 stop_consistency.py --summary --out /tmp/stop_cons_test3 >> $L/dry3_consistency.log 2>&1 || fail "dry run stop_consistency --summary"
rm -rf /tmp/stop_long_test3 /tmp/stop_cons_test3

HIP_VISIBLE_DEVICES=4 python3 stop_event_ab.py --kernels $K > $L/event_ab3.log 2>&1 || fail "stop_event_ab"
HIP_VISIBLE_DEVICES=4 python3 stop_long.py --reps 3 --kernels $K > $L/long3_gpuA.log 2>&1 || fail "stop_long GPU A"
HIP_VISIBLE_DEVICES=6 python3 stop_long.py --reps 1 --rep0 3 --kernels $K > $L/long3_gpuB.log 2>&1 || fail "stop_long GPU B"
amd-smi process > $L/amd_smi_mid3.txt 2>&1

for h in 3 0 7 4; do
  HIP_VISIBLE_DEVICES=$h python3 stop_consistency.py --procs 4 > $L/consistency_hip$h.log 2>&1 &
done
wait
amd-smi process > $L/amd_smi_after3.txt 2>&1

python3 stop_event_ab.py --summary > $L/summary3.log 2>&1
python3 stop_long.py --summary >> $L/summary3.log 2>&1
python3 stop_sim.py >> $L/summary3.log 2>&1
python3 stop_consistency.py --summary >> $L/summary3.log 2>&1
echo "CHAIN3 DONE ($(date -u +%T))" > $L/chain3_done.txt
