#!/bin/bash
# Level shifts: 1800 s runs from idle-cold on GPU A (HIP 4), about 5.3 h: read64 and skinny64_nt 4 each,
# then read1g 2 as the quiet control -> results/stop/long1800. Node log as in chain 8: logs/node9.log.
# The sampler keeps its raw tables in memory and writes them at exit within 30 s; if the first 1800 s
# run fails, the chain falls back to 900 s runs, 8 each (read1g 4) -> results/stop/long900x8.
# Started by chain_watch.sh once the node is idle.
cd "$(dirname "$0")/../../.."
# a ROCR_/CUDA_VISIBLE_DEVICES inherited from the launching shell would hide the GPUs HIP_VISIBLE_DEVICES picks
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/stop/logs
fail() { echo "FAILED: $1 ($(date -u +%T))" > $L/chain9_done.txt; pkill -INT -f "pm_sampler --bdf 0000:f5:00.0"; exit 1; }
amd-smi process > $L/amd_smi_before9.txt 2>&1
python3 node_idle.py --gpus 7 > $L/idle_before9.txt 2>&1 || fail "GPU A (amd-smi 7) is busy at the start (idle_before9.txt)"

{ amd-smi list
  while true; do
    echo "=== $(date +%s.%N) $(date -u +%FT%TZ)"
    cat /proc/loadavg
    amd-smi process
    amd-smi metric --power
    sleep 10
  done; } > $L/node9.log 2>&1 &
NODE=$!
trap 'kill $NODE 2>/dev/null' EXIT
echo "chain9 start $(date -u +%FT%TZ)" > $L/chain9_times.txt

OUT=results/stop/long1800
SEC=1800; P=4; PC=2
if ! HIP_VISIBLE_DEVICES=4 python3 stop_start.py --mode cold --seconds $SEC --procs $P --kernels read64,skinny64_nt \
     --out $OUT > $L/long1800.log 2>&1; then
  ls $OUT/*.json > /dev/null 2>&1 && fail "long1800 after the first run (long1800.log)"
  echo "the first 1800 s run failed; falling back to 900 s x 8 ($(date -u +%T))" >> $L/chain9_times.txt
  OUT=results/stop/long900x8
  SEC=900; P=8; PC=4
  HIP_VISIBLE_DEVICES=4 python3 stop_start.py --mode cold --seconds $SEC --procs $P --kernels read64,skinny64_nt \
    --out $OUT > $L/long900x8.log 2>&1 || fail "fallback 900 s (long900x8.log)"
fi
HIP_VISIBLE_DEVICES=4 python3 stop_start.py --mode cold --seconds $SEC --procs $PC --kernels read1g \
  --out $OUT > $L/long1800_read1g.log 2>&1 || fail "read1g control (long1800_read1g.log)"
amd-smi process > $L/amd_smi_after9.txt 2>&1
echo "end $(date -u +%FT%TZ)" >> $L/chain9_times.txt
echo "CHAIN9 DONE ($(date -u +%T))" > $L/chain9_done.txt
