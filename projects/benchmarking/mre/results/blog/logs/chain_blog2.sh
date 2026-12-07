#!/bin/bash
# Blog sweep, phase A continued on physical GPU 5 (HIP 7, 0000:95:00.0): the profiler runs, without skinny64 under --pmc.
# skinny64_pmc8_r0 hung in chain A (18 min inside the ring build / graph sizing under rocprofv3 --pmc with eight counters,
# GPU busy at idle power; killed). One bounded attempt of skinny64 with one counter comes last (10 min limit).
# Start from projects/benchmarking/mre:  tmux new-session -d -s blogA2 "$(pwd)/results/blog/logs/chain_blog2.sh"
cd "$(dirname "$0")/../../.."
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/blog/logs
T=$L/chainA2_times.txt
echo "chainA2 start $(date -u +%FT%TZ)" >> $T
python3 gpu_thermal_log.py --out results/blog/node/thermal_phaseA2 > $L/thermal_phaseA2.log 2>&1 &
TH=$!
python3 node_watch.py --out results/blog/node/watch_phaseA2 > $L/watch_phaseA2.log 2>&1 &
NW=$!
trap 'kill -INT $TH $NW 2>/dev/null' EXIT
step() {
  local name=$1; shift
  if ! python3 blog_common.py --idle 0000:95:00.0 --free-gb 20 > $L/check_$name.txt 2>&1; then
    echo "$name SKIPPED $(date -u +%FT%TZ): $(cat $L/check_$name.txt)" >> $T; return 1; fi
  echo "$name start $(date -u +%FT%TZ)" >> $T
  HIP_VISIBLE_DEVICES=7 "$@" > $L/$name.log 2>&1
  echo "$name end $(date -u +%FT%TZ) rc $?" >> $T
}
step profiler_a python3 blog_profiler.py --groups gemm_pb,gemm_lp,read64
step profiler_b python3 blog_profiler.py --groups skinny64 --conds recipe,trace,att
step profiler_skinny_pmc1 timeout -s KILL 600 python3 blog_profiler.py --groups skinny64 --conds pmc1
pkill -INT -f "profiler/skinny64_pmc1_r0_pmraw.npz" 2>/dev/null
echo "chainA2 end $(date -u +%FT%TZ)" >> $T
echo "CHAIN A2 DONE ($(date -u +%T))" > $L/chainA2_done.txt
