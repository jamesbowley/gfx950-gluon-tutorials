#!/bin/bash
# The benchmarking recipe, tested directly (stop_recipe.py --mode fixed), after chain 11, on HIP 1
# (0000:05:00.0). Each run: one process, up to 100 separately allocated input sets (64 GiB budget),
# 0.5 s untimed, then 2 s timed; runs back to back, no interleaving.
# a. one session warm-up: gemm_pb, 60 s untimed;
# b. calibration: 12 runs each of gemm_pb, read64, gemm_short, skinny64_nt (the SD of one result);
# c. known changes, exactly k / N more work: gemm_pb N = 128 (+1, +0.78%), read64 N = 342 (+3, +0.88%),
#    4 runs of A, then 4 of B;
# d. calibration again for gemm_pb and read64, 4 runs each (does the session move?).
# About 30 to 45 min -> results/stop/recipe. Node log: logs/node12.log.
# Runs after chain11.sh in the same tmux session (see chain_watch.sh).
cd "$(dirname "$0")/../../.."
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/stop/logs
G=1      # HIP index
AMD=0    # the same GPU in amd-smi's numbering
BDF=0000:05:00.0
N=12
fail() { echo "FAILED: $1 ($(date -u +%T))" > $L/chain${N}_done.txt; pkill -INT -f "pm_sampler --bdf $BDF"; exit 1; }

grep -q "CHAIN11 DONE" $L/chain11_done.txt 2>/dev/null || fail "chain 11 did not finish"
sleep 30
amd-smi process > $L/amd_smi_before$N.txt 2>&1
python3 node_idle.py --gpus $AMD > $L/idle_before$N.txt 2>&1 || fail "HIP $G is busy at the start (idle_before$N.txt)"

{ amd-smi list
  while true; do
    echo "=== $(date +%s.%N) $(date -u +%FT%TZ)"
    cat /proc/loadavg
    amd-smi process
    amd-smi metric --power
    sleep 10
  done; } > $L/node$N.log 2>&1 &
NODE=$!
trap 'kill $NODE 2>/dev/null' EXIT
echo "chain$N start $(date -u +%FT%TZ)" > $L/chain${N}_times.txt
run() { HIP_VISIBLE_DEVICES=$G python3 stop_recipe.py "$@" >> $L/recipe$N.log 2>&1; }

D=/tmp/stop_dry$N
rm -rf $D
HIP_VISIBLE_DEVICES=$G python3 stop_recipe.py --kernel read64 --runs 2 --out $D > $L/dry$N.log 2>&1 || fail "dry run read64 (dry$N.log)"
HIP_VISIBLE_DEVICES=$G python3 stop_recipe.py --kernel skinny64_nt --n-fixed 64 --extra 1 --out $D >> $L/dry$N.log 2>&1 \
  || fail "dry run skinny64_nt (dry$N.log)"
[ "$(ls $D/*_r[01].json | wc -l)" -eq 3 ] || fail "dry run: missing results"
rm -rf $D
echo "dry run done $(date -u +%FT%TZ)" >> $L/chain${N}_times.txt

run --kernel gemm_pb --runs 1 --warm-s 60 --name warmup || fail "warm-up"
for k in gemm_pb read64 gemm_short skinny64_nt; do run --kernel $k --runs 12 --name cal1_$k || fail "calibration $k"; done
echo "calibration done $(date -u +%FT%TZ)" >> $L/chain${N}_times.txt
run --kernel gemm_pb --n-fixed 128 --extra 0 --runs 4 || fail "gemm_pb A"
run --kernel gemm_pb --n-fixed 128 --extra 1 --runs 4 || fail "gemm_pb B"
run --kernel read64 --n-fixed 342 --extra 0 --runs 4 || fail "read64 A"
run --kernel read64 --n-fixed 342 --extra 3 --runs 4 || fail "read64 B"
echo "known changes done $(date -u +%FT%TZ)" >> $L/chain${N}_times.txt
for k in gemm_pb read64; do run --kernel $k --runs 4 --name cal2_$k || fail "calibration 2 $k"; done
amd-smi process > $L/amd_smi_after$N.txt 2>&1
python3 stop_recipe.py --summary > /dev/null 2>&1
echo "end $(date -u +%FT%TZ)" >> $L/chain${N}_times.txt
echo "CHAIN$N DONE ($(date -u +%T))" > $L/chain${N}_done.txt
