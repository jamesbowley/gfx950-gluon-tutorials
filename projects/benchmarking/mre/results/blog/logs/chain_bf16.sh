#!/bin/bash
# BF16 reruns for the kernel-timing post (BF16_UPDATE_PLAN.md, MI355X), one queue per GPU, each on the GPU of the
# original FP16 run:
#   ROCr 7 = 0000:95:00.0: Figure 3 large row, then Figure 1 large column (its loop size uses the Figure 3 result)
#   ROCr 2 = 0000:65:00.0: Figure 8 ratio and equal-count sweeps, then a fresh-process repeat of both
#   ROCr 5 = 0000:85:00.0: three more large-GEMM cold starts (Figure 6 settling check), then the Figure 2 trace
# Before every step: the GPU looks idle in sysfs and 20 GB are free (blog_common.py; no amd-smi, which would
# pause every GPU of the node). Every step resumes: finished runs are skipped.
# Start from projects/benchmarking/mre:  tmux new-session -d -s bf16 "$(pwd)/results/blog/logs/chain_bf16.sh"
cd "$(dirname "$0")/../../.."
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export PYTHONPATH="/home/jbowley/repos/aiter${PYTHONPATH:+:$PYTHONPATH}"
L=results/blog/logs/bf16
mkdir -p $L
T=$L/times.txt
echo "chain_bf16 start $(date -u +%FT%TZ)" >> $T
python3 gpu_thermal_log.py --out results/blog/node/thermal_bf16 > $L/thermal.log 2>&1 &
TH=$!
python3 node_watch.py --out results/blog/node/watch_bf16 > $L/watch.log 2>&1 &
NW=$!
trap 'kill -INT $TH $NW 2>/dev/null; wait $TH $NW' EXIT   # wait: the loggers save on exit, and the tmux session's hangup would kill them first

step() {   # step <ROCr> <BDF> <name> <command...>
  local rocr=$1 bdf=$2 name=$3; shift 3
  if ! python3 blog_common.py --idle $bdf --free-gb 20 > $L/check_$name.txt 2>&1; then
    echo "$name SKIPPED $(date -u +%FT%TZ): $(cat $L/check_$name.txt)" >> $T; return 1; fi
  echo "$name start $(date -u +%FT%TZ)" >> $T
  ROCR_VISIBLE_DEVICES=$rocr "$@" > $L/$name.log 2>&1
  local rc=$?
  echo "$name end $(date -u +%FT%TZ) rc $rc" >> $T
  return $rc
}

R=results/blog
gpu95() {
  step 7 0000:95:00.0 fig3 python3 blog_warm.py --groups gemm_pb_bf16 --seed 0 --rounds 4 --block-s 5 \
    --out $R/figure3_bf16_dec15/gpu5 &&
  step 7 0000:95:00.0 fig1 python3 blog_naive.py --groups gemm_pb_bf16 --reps 10 --out $R/naive10_bf16
  echo "GPU95 DONE $(date -u +%T)" > $L/gpu95_done.txt
}
gpu65() {
  for run in interleave_bf16_dec15 interleave_groups_bf16_dec15 interleave_bf16_dec15_repeat \
             interleave_groups_bf16_dec15_repeat; do
    case $run in *groups*) g=--grouped ;; *) g= ;; esac
    step 2 0000:65:00.0 $run python3 blog_interleave.py --dtype bfloat16 $g --out $R/$run &&
      python3 blog_interleave_report.py $R/$run > $L/${run}_report.log 2>&1
  done
  echo "GPU65 DONE $(date -u +%T)" > $L/gpu65_done.txt
}
gpu85() {
  step 5 0000:85:00.0 cold_repeat python3 blog_bf16_timing.py cold --out $R/bf16_timing/cold_repeat \
    --only gemm_pb_cold_r0 gemm_pb_cold_r1 gemm_pb_cold_r2
  if [ ! -f $R/timeline_bf16_dec15/elapsed_ns.json ]; then
    step 5 0000:85:00.0 fig2 env BLOG_TRACE=1 rocprofv3 --sys-trace --selected-regions --output-format csv \
      -d $R/timeline_bf16_dec15 -o trace -- python3 blog_timeline.py $R/timeline_bf16_dec15
  fi
  python3 blog_timeline.py $R/timeline_bf16_dec15 $R/timeline_bf16_dec15/timeline.csv > $L/fig2_extract.log 2>&1
  echo "GPU85 DONE $(date -u +%T)" > $L/gpu85_done.txt
}
gpu95 & P1=$!
gpu65 & P2=$!
gpu85 & P3=$!
wait $P1 $P2 $P3
echo "chain_bf16 end $(date -u +%FT%TZ)" >> $T
echo "CHAIN BF16 DONE ($(date -u +%T))" > $L/done.txt
