#!/bin/bash
# Blog sweep, full-mode re-runs (8 Dec), on physical GPUs 5 and 6 only:
#   physical 6 = HIP 6 = 0000:e5:00.0: do_bench --full (gemm_pb, read64), then fills --full (gemm_pb, gemm_lp)
#   physical 5 = HIP 7 = 0000:95:00.0: do_bench --full (skinny64, gemm_short), fills --full (gemm_short_pb),
#                                      the ablation with the prologue's loads kept (ablation2), warm cache (warm)
# --full: one process per condition and repeat (3), its own warm-up to the stopping test, 8 measured blocks.
# Start from projects/benchmarking/mre:  tmux new-session -d -s blog3 "$(pwd)/results/blog/logs/chain_blog3.sh"
cd "$(dirname "$0")/../../.."
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/blog/logs
T=$L/chain3_times.txt
echo "chain3 start $(date -u +%FT%TZ)" >> $T
python3 gpu_thermal_log.py --out results/blog/node/thermal_chain3 > $L/thermal_chain3.log 2>&1 &
TH=$!
python3 node_watch.py --out results/blog/node/watch_chain3 > $L/watch_chain3.log 2>&1 &
NW=$!
trap 'kill -INT $TH $NW 2>/dev/null; wait $TH $NW' EXIT
step() {   # step <HIP> <BDF> <name> <command...>
  local hip=$1 bdf=$2 name=$3; shift 3
  if ! python3 blog_common.py --idle $bdf --free-gb 20 > $L/check_$name.txt 2>&1; then
    echo "$name SKIPPED $(date -u +%FT%TZ): $(cat $L/check_$name.txt)" >> $T; return 1; fi
  echo "$name start $(date -u +%FT%TZ)" >> $T
  HIP_VISIBLE_DEVICES=$hip "$@" > $L/$name.log 2>&1
  echo "$name end $(date -u +%FT%TZ) rc $?" >> $T
}
gpu6() {
  step 6 0000:e5:00.0 dobench_full_a python3 blog_dobench.py --full --groups gemm_pb,read64
  step 6 0000:e5:00.0 fills_full_a python3 blog_fills.py --full --groups gemm_pb,gemm_lp --conds randn,trig,uniform,hpl
  echo "GPU6 DONE $(date -u +%T)" > $L/chain3_gpu6_done.txt
}
gpu5() {
  step 7 0000:95:00.0 dobench_full_b python3 blog_dobench.py --full --groups skinny64,gemm_short
  step 7 0000:95:00.0 fills_full_b python3 blog_fills.py --full --groups gemm_short_pb --conds randn,trig,uniform,hpl
  step 7 0000:95:00.0 ablation2 python3 blog_ablation.py --groups square_pb_loop,square_lp_loop
  step 7 0000:95:00.0 warm python3 blog_warm.py
  echo "GPU5 DONE $(date -u +%T)" > $L/chain3_gpu5_done.txt
}
gpu6 & P6=$!
gpu5 & P5=$!
wait $P6 $P5
echo "chain3 end $(date -u +%FT%TZ)" >> $T
echo "CHAIN 3 DONE ($(date -u +%T))" > $L/chain3_done.txt
