#!/bin/bash
# BF16 Figures 4-5 (blog_strip.py) on ROCr 2 = 0000:65:00.0, the GPU of the FP16 strip runs.
# The default-clock run starts once chain_bf16.sh has finished with this GPU. The capped runs wait until every
# chain_bf16.sh queue and the Figure 1 rerun are done: amd-smi pauses every GPU of the node. Each cap is checked in sysfs before its run
# and the GPU's clocks are reset on exit. If the cap cannot be set from here (read-only /sys in a container),
# the capped runs are skipped and logged; set the cap on the host and run blog_strip.py --label sclk<MHz> by hand.
# Start from projects/benchmarking/mre:  tmux new-session -d -s bf16strip "$(pwd)/results/blog/logs/chain_bf16_strip.sh"
cd "$(dirname "$0")/../../.."
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export PYTHONPATH="/home/jbowley/repos/aiter${PYTHONPATH:+:$PYTHONPATH}"
L=results/blog/logs/bf16
T=$L/times.txt
BDF=0000:65:00.0
OUT=results/blog/strip_bf16_dec15
CONDS=gemm_pb,gemm_pb_relu,gemm_pb_reassembled,gemm_pb_loop_no_global,gemm_pb_loop_no_lds,gemm_pb_no_lds
CAPS="2080 2200 2300"

od_max() { sed -n '/OD_SCLK/,/^[A-Z]/p' /sys/bus/pci/devices/$BDF/pp_od_clk_voltage | sed -n '3s/.*: *\([0-9]*\)Mhz/\1/p'; }
perf() { cat /sys/bus/pci/devices/$BDF/power_dpm_force_performance_level; }
strip() {   # strip <label>
  if ! python3 blog_common.py --idle $BDF --free-gb 20 > $L/check_strip_$1.txt 2>&1; then
    echo "strip_$1 SKIPPED $(date -u +%FT%TZ): $(cat $L/check_strip_$1.txt)" >> $T; return 1; fi
  echo "strip_$1 start $(date -u +%FT%TZ) perf $(perf) od_max $(od_max)" >> $T
  ROCR_VISIBLE_DEVICES=2 python3 blog_strip.py --label $1 --dtype bfloat16 --conds $CONDS --out $OUT > $L/strip_$1.log 2>&1
  local rc=$?
  echo "strip_$1 end $(date -u +%FT%TZ) rc $rc" >> $T
  return $rc
}

while [ ! -f $L/gpu65_done.txt ]; do sleep 30; done
[ "$(perf)" = auto ] && [ "$(od_max)" = 2400 ] && strip free

while [ ! -f $L/done.txt ] || [ ! -f $L/fig1_done.txt ]; do sleep 30; done
trap 'amd-smi reset -g $BDF -c >> $L/strip_caps.log 2>&1; echo "reset $(date -u +%FT%TZ): perf $(perf) od_max $(od_max)" >> $T' EXIT
for cap in $CAPS; do
  amd-smi set -g $BDF -L sclk max $cap >> $L/strip_caps.log 2>&1
  if [ "$(od_max)" != "$cap" ]; then
    echo "strip_sclk$cap NOT RUN $(date -u +%FT%TZ): OD_SCLK max is $(od_max) MHz after amd-smi set (see strip_caps.log)" >> $T
    break
  fi
  strip sclk$cap
done
python3 blog_strip.py --summary --out $OUT > $L/strip_summary.log 2>&1
echo "STRIP DONE ($(date -u +%T))" > $L/strip_done.txt
