#!/bin/bash
# The GPU runs that complete mres/results/existing/summary.md, on HIP 1 (0000:05:00.0, the GPU of nested/, recipe/
# and repeat/), one after the other, nothing else on the node:
# 1+2. stop_span.py: per kernel (gemm_pb, gemm_lp, read64, skinny64_nt) 12 slots of about 150 s: the recipe's
#      0.5 s + 2 s on one long-lived allocation, then a fresh process with a new allocation, alternating -> the SD
#      of one result over 30 min, and what a new process adds at the same spacing (~2.2 h) -> results/stop/span
# 3.   stop_nested.py for gemm_lp (6 processes x 8 rings x 2 blocks, ~25 min) -> results/stop/nested_lp
#      stop_repeat.py for gemm_lp (3 cold repeats of 900 s on one allocation, ~55 min) -> results/stop/repeat_lp
# 4.   stop_ringsize.py for skinny64_nt (rings of 2, 4, 8, 16 sets, 2 processes, ~15 min) -> results/stop/ringsize_nt
# Start from projects/benchmarking/mre:  tmux new-session -d -s span "$(pwd)/results/stop/logs/chain_span.sh"
cd "$(dirname "$0")/../../.."
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/stop/logs
G=1      # HIP index
AMD=0    # the same GPU in amd-smi's numbering
BDF=0000:05:00.0
N=span
fail() { echo "FAILED: $1 ($(date -u +%T))" > $L/chain_${N}_done.txt; pkill -INT -f "pm_sampler --bdf $BDF"; exit 1; }

amd-smi process > $L/amd_smi_before_$N.txt 2>&1
python3 node_idle.py --gpus all > $L/idle_before_$N.txt 2>&1 || fail "the node is busy at the start (idle_before_$N.txt)"
{ amd-smi list
  while true; do
    echo "=== $(date +%s.%N) $(date -u +%FT%TZ)"
    cat /proc/loadavg
    amd-smi process
    amd-smi metric --power
    sleep 10
  done; } > $L/node_$N.log 2>&1 &
NODE=$!
trap 'kill $NODE 2>/dev/null' EXIT
T=$L/chain_${N}_times.txt
echo "chain_$N start $(date -u +%FT%TZ)" > $T
export HIP_VISIBLE_DEVICES=$G

python3 stop_span.py --kernels gemm_pb,gemm_lp,read64,skinny64_nt > $L/span.log 2>&1 || fail "span (span.log)"
echo "span done $(date -u +%FT%TZ)" >> $T
python3 stop_nested.py --kernels gemm_lp --procs 6 --out results/stop/nested_lp > $L/nested_lp.log 2>&1 || fail "nested gemm_lp (nested_lp.log)"
echo "nested_lp done $(date -u +%FT%TZ)" >> $T
python3 stop_ringsize.py --kernels skinny64_nt --procs 2 --out results/stop/ringsize_nt > $L/ringsize_nt.log 2>&1 || fail "ringsize skinny64_nt (ringsize_nt.log)"
echo "ringsize_nt done $(date -u +%FT%TZ)" >> $T
python3 stop_repeat.py --kernels gemm_lp --reps 3 --out results/stop/repeat_lp > $L/repeat_lp.log 2>&1 || fail "repeat gemm_lp (repeat_lp.log)"
echo "repeat_lp done $(date -u +%FT%TZ)" >> $T

amd-smi process > $L/amd_smi_after_$N.txt 2>&1
echo "end $(date -u +%FT%TZ)" >> $T
echo "CHAIN_${N} DONE ($(date -u +%T))" > $L/chain_${N}_done.txt
