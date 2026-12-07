#!/bin/bash
# Blog sweep, phase A, on physical GPUs 5 and 6 only (physical 2 and 7 belong to other runs and are not touched):
#   physical 6 = HIP 6 = 0000:e5:00.0: fills (started by start_fills.sh; waited for here), ablation, do_bench
#   physical 5 = HIP 7 = 0000:95:00.0: neighbours, profiler
# Before every step: the GPU looks idle in sysfs and 20 GB are free (blog_common.py; no amd-smi, which would
# pause every GPU of the node). Node loggers (every GPU's firmware temperatures and power at 10 Hz, every process
# holding a GPU context at 20 Hz) run for the whole phase. Every step resumes: finished runs are skipped.
# Start from projects/benchmarking/mre:  tmux new-session -d -s blogA "$(pwd)/results/blog/logs/chain_blog1.sh"
cd "$(dirname "$0")/../../.."
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/blog/logs
T=$L/chainA_times.txt
echo "chainA start $(date -u +%FT%TZ)" >> $T
python3 gpu_thermal_log.py --out results/blog/node/thermal_phaseA > $L/thermal_phaseA.log 2>&1 &
TH=$!
python3 node_watch.py --out results/blog/node/watch_phaseA > $L/watch_phaseA.log 2>&1 &
NW=$!
trap 'kill -INT $TH $NW 2>/dev/null; wait $TH $NW' EXIT   # wait: the loggers save on exit, and the tmux session's hangup would kill them first

step() {   # step <HIP> <BDF> <name> <command...>
  local hip=$1 bdf=$2 name=$3; shift 3
  if ! python3 blog_common.py --idle $bdf --free-gb 20 > $L/check_$name.txt 2>&1; then
    echo "$name SKIPPED $(date -u +%FT%TZ): $(cat $L/check_$name.txt)" >> $T; return 1; fi
  echo "$name start $(date -u +%FT%TZ)" >> $T
  HIP_VISIBLE_DEVICES=$hip "$@" > $L/$name.log 2>&1
  local rc=$?
  echo "$name end $(date -u +%FT%TZ) rc $rc" >> $T
  return $rc
}

gpu6() {
  while [ ! -f $L/fills_done.txt ]; do sleep 20; done
  step 6 0000:e5:00.0 fills python3 blog_fills.py     # resumes: finished groups are skipped
  step 6 0000:e5:00.0 ablation python3 blog_ablation.py
  step 6 0000:e5:00.0 dobench python3 blog_dobench.py
  echo "GPU6 QUEUE DONE $(date -u +%T)" > $L/chainA_gpu6_done.txt
}
gpu5() {
  step 7 0000:95:00.0 neighbours python3 blog_neighbours.py
  step 7 0000:95:00.0 profiler python3 blog_profiler.py
  echo "GPU5 QUEUE DONE $(date -u +%T)" > $L/chainA_gpu5_done.txt
}
gpu6 & P6=$!
gpu5 & P5=$!
wait $P6 $P5
echo "chainA end $(date -u +%FT%TZ)" >> $T
echo "CHAIN A DONE ($(date -u +%T))" > $L/chainA_done.txt
