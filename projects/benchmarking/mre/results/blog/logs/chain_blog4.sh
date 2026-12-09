#!/bin/bash
# Chain 3 resumed (8 Dec) after it stopped at 20 GB free (the shared overlay root is being filled from outside
# this container; the sweep writes under 2 GB). Threshold now 8 GB. One queue per GPU:
#   chain_blog4.sh 5   physical 5 = HIP 7: do_bench --full (skinny64, gemm_short), fills --full (gemm_short_pb),
#                      ablation with the prologue's loads kept, warm cache
#   chain_blog4.sh 6   physical 6 = HIP 6: do_bench --full (gemm_pb, read64), fills --full (gemm_pb, gemm_lp)
# Start from projects/benchmarking/mre:  tmux new-session -d -s blog4_5 "$(pwd)/results/blog/logs/chain_blog4.sh 5"
cd "$(dirname "$0")/../../.."
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
Q=$1
L=results/blog/logs
T=$L/chain4_q${Q}_times.txt
echo "chain4 q$Q start $(date -u +%FT%TZ)" >> $T
python3 gpu_thermal_log.py --out results/blog/node/thermal_chain4_q$Q > $L/thermal_chain4_q$Q.log 2>&1 &
TH=$!
python3 node_watch.py --out results/blog/node/watch_chain4_q$Q > $L/watch_chain4_q$Q.log 2>&1 &
NW=$!
trap 'kill -INT $TH $NW 2>/dev/null; wait $TH $NW' EXIT
step() {   # step <HIP> <BDF> <name> <command...>
  local hip=$1 bdf=$2 name=$3; shift 3
  for i in $(seq 1 12); do   # the previous process may still be releasing its memory
    python3 blog_common.py --idle $bdf --free-gb 8 > $L/check_$name.txt 2>&1 && break; sleep 10; done
  if ! python3 blog_common.py --idle $bdf --free-gb 8 > $L/check_$name.txt 2>&1; then
    echo "$name SKIPPED $(date -u +%FT%TZ): $(cat $L/check_$name.txt)" >> $T; return 1; fi
  echo "$name start $(date -u +%FT%TZ)" >> $T
  HIP_VISIBLE_DEVICES=$hip "$@" > $L/$name.log 2>&1
  echo "$name end $(date -u +%FT%TZ) rc $?" >> $T
}
if [ "$Q" = 5 ]; then
  step 7 0000:95:00.0 dobench_full_b2 python3 blog_dobench.py --full --groups skinny64,gemm_short
  step 7 0000:95:00.0 fills_full_b python3 blog_fills.py --full --groups gemm_short_pb --conds randn,trig,uniform,hpl
  step 7 0000:95:00.0 ablation2 python3 blog_ablation.py --groups square_pb_loop,square_lp_loop
  step 7 0000:95:00.0 warm python3 blog_warm.py
else
  while tmux has-session -t blog3 2>/dev/null; do sleep 20; done   # chain 3's GPU 6 run finishes first
  step 6 0000:e5:00.0 dobench_full_a2 python3 blog_dobench.py --full --groups gemm_pb,read64
  step 6 0000:e5:00.0 fills_full_a python3 blog_fills.py --full --groups gemm_pb,gemm_lp --conds randn,trig,uniform,hpl
fi
echo "chain4 q$Q end $(date -u +%FT%TZ)" >> $T
echo "CHAIN 4 Q$Q DONE ($(date -u +%T))" > $L/chain4_q${Q}_done.txt
