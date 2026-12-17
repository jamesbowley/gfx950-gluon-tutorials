#!/bin/bash
# The missing MI355X BF16 results (docs/blog/drafts/kernel-timing/revised-a-v2/BF16_RUN_PLAN.md), steps 1 and 2.
#   preflight on 0000:95:00.0 (HIP 7); stops the chain if a stop condition is met
#   lane A, 0000:95:00.0 (HIP 7): fills, do_bench flush (--full), profiler, Table 6 row (ROCr 7, the Figure 1 protocol),
#           then clock accuracy once lanes B and C are done (it needs no other GPU context on the node)
#   lane B, 0000:85:00.0 (HIP 5): settling (start states), then the gemm_pb_bf16 bursts again
#   lane C, 0000:65:00.0 (HIP 2): .cg reversal (--full), bursts gemm_pb_bf16 and gemm_lp_bf16, allocation (two processes)
#   job 10, all eight GPUs: blog_parts.py on gemm_pb_bf16, after the three lanes, when every GPU looks idle
# Before every step: the GPU looks idle in sysfs and 20 GB are free (blog_common.py; no amd-smi). Node loggers run
# throughout. Resumes: a finished step (<name>.done) is skipped, and the scripts skip their finished runs.
# FW_EXPECT: the PMFW every lane GPU must report (endnote [c]: 04.86.18.00); ALLOW_FW=1 runs on whatever is there.
# Start from projects/benchmarking/mre:  tmux new-session -d -s bf16rerun "$(pwd)/results/blog/logs/chain_bf16_rerun.sh"
cd "$(dirname "$0")/../../.."
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export PYTHONPATH="/home/jbowley/repos/aiter${PYTHONPATH:+:$PYTHONPATH}"
L=results/blog/logs/bf16_rerun
mkdir -p $L
[ -f $L/date.txt ] || echo "dec$(date -u +%d)" > $L/date.txt
D=$(cat $L/date.txt)
T=$L/times.txt
A=0000:95:00.0
B=0000:85:00.0
C=0000:65:00.0
FW_EXPECT=${FW_EXPECT:-0x4561200}
echo "chain start $(date -u +%FT%TZ), suffix _bf16_$D" >> $T

fw=$(python3 -c "
from timing_common import pm_sampler as pm
print(' '.join(hex(pm.HEADER.unpack_from(open(f'/sys/bus/pci/devices/{b}/pm_metrics','rb').read(pm.READ_BYTES))[3])
               for b in '$A $B $C'.split()))")
echo "PMFW $A $B $C: $fw (expected $FW_EXPECT)" >> $T
for v in $fw; do
  if [ "$v" != "$FW_EXPECT" ] && [ "$ALLOW_FW" != "1" ]; then
    echo "STOPPED: PMFW $v is not $FW_EXPECT (set ALLOW_FW=1 to run anyway)" >> $T; exit 1; fi
done

S=$(date -u +%H%M)   # a restart keeps the earlier loggers' files
python3 gpu_thermal_log.py --out results/blog/node/thermal_bf16_rerun_${D}_$S > $L/thermal_$S.log 2>&1 &
TH=$!
python3 node_watch.py --out results/blog/node/watch_bf16_rerun_${D}_$S > $L/watch_$S.log 2>&1 &
NW=$!
trap 'kill -INT $TH $NW 2>/dev/null; wait $TH $NW' EXIT   # the loggers save on exit

step() {   # step <visible-devices assignment> <BDF> <name> <command...>
  local vis=$1 bdf=$2 name=$3; shift 3
  if [ -f $L/$name.done ]; then echo "$name done, skipped $(date -u +%FT%TZ)" >> $T; return 0; fi
  local tries=0   # the previous process's memory takes a few seconds to be released: wait up to 10 min
  until python3 blog_common.py --idle $bdf --free-gb 20 > $L/check_$name.txt 2>&1; do
    tries=$((tries + 1))
    if [ $tries -ge 60 ]; then echo "$name SKIPPED $(date -u +%FT%TZ): $(cat $L/check_$name.txt)" >> $T; return 1; fi
    sleep 10
  done
  echo "$name start $(date -u +%FT%TZ)" >> $T
  env $vis "$@" > $L/$name.log 2>&1
  local rc=$?
  echo "$name end $(date -u +%FT%TZ) rc $rc" >> $T
  [ $rc -eq 0 ] && touch $L/$name.done
  return $rc
}

if ! step HIP_VISIBLE_DEVICES=7 $A preflight python3 blog_bf16_preflight.py --out results/blog/preflight_bf16_$D; then
  echo "STOPPED after the preflight: see results/blog/preflight_bf16_$D/summary.md" >> $T; exit 1
fi

laneA() {
  step HIP_VISIBLE_DEVICES=7 $A fills python3 blog_fills.py --groups gemm_pb_bf16,gemm_lp_bf16,skinny64_bf16 \
    --out results/blog/fills_bf16_$D
  step HIP_VISIBLE_DEVICES=7 $A dobench python3 blog_dobench.py --groups skinny64_bf16,gemm_pb_bf16 --full \
    --out results/blog/dobench_bf16_$D
  step HIP_VISIBLE_DEVICES=7 $A profiler python3 blog_profiler.py --groups gemm_pb_bf16,gemm_lp_bf16,read64 \
    --out results/blog/profiler_bf16_$D
  step ROCR_VISIBLE_DEVICES=7 $A naive python3 blog_naive.py --groups skinny64_bf16 --reps 10 \
    --out results/blog/naive10_skinny64_bf16_$D
  while [ ! -f $L/laneB_done.txt ] || [ ! -f $L/laneC_done.txt ]; do sleep 30; done
  step HIP_VISIBLE_DEVICES=7 $A clock python3 blog_clock_accuracy.py --bdf $A --smi \
    --only overhead,pb_randn_bf16,pb_zeros_bf16,lp_randn_bf16,pb_gaps_bf16,pb_neighbour_bf16 \
    --out results/blog/clock_accuracy_bf16_$D
  echo "LANE A DONE $(date -u +%T)" > $L/laneA_done.txt
}
laneB() {
  step HIP_VISIBLE_DEVICES=5 $B startstate python3 stop_startstate.py --kernels gemm_pb_bf16 \
    --out results/stop/startstate_bf16_$D
  step HIP_VISIBLE_DEVICES=5 $B gemmgap_pb_gpu85 python3 blog_gemmgap.py --target gemm_pb_bf16 --out gemmgap_gpu85_bf16_$D
  echo "LANE B DONE $(date -u +%T)" > $L/laneB_done.txt
}
laneC() {
  step HIP_VISIBLE_DEVICES=2 $C cgflip python3 blog_cgflip.py --groups m512_bf16 --full --out results/blog/cgflip_bf16_$D
  step HIP_VISIBLE_DEVICES=2 $C gemmgap_pb python3 blog_gemmgap.py --target gemm_pb_bf16 --out gemmgap_bf16_$D
  step HIP_VISIBLE_DEVICES=2 $C gemmgap_lp python3 blog_gemmgap.py --target gemm_lp_bf16 --out gemmgap_bf16_$D
  step HIP_VISIBLE_DEVICES=2 $C alloc_p0 python3 mre_alloc.py --dtype bfloat16 --tag p0 --out results/blog/alloc_bf16_$D
  step HIP_VISIBLE_DEVICES=2 $C alloc_p1 python3 mre_alloc.py --dtype bfloat16 --tag p1 --out results/blog/alloc_bf16_$D
  echo "LANE C DONE $(date -u +%T)" > $L/laneC_done.txt
}
laneA & PA=$!
laneB & PB=$!
laneC & PC=$!
wait $PA $PB $PC
# job 10, the whole node: every GPU idle first
ALL=0000:05:00.0,0000:15:00.0,0000:65:00.0,0000:75:00.0,0000:85:00.0,0000:95:00.0,0000:e5:00.0,0000:f5:00.0
step BLOG_NODE=1 $ALL parts python3 blog_parts.py --gpus 0,1,2,3,4,5,6,7 --kernels gemm_pb_bf16 \
  --dobench-kernel gemm_pb_bf16 --out results/blog/parts_bf16_$D
echo "chain end $(date -u +%FT%TZ)" >> $T
echo "CHAIN DONE ($(date -u +%T))" > $L/chain_done.txt
