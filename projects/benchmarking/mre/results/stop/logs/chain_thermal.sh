#!/bin/bash
# What the wobble and the drift are: loaded runs between long idle stretches, with every GPU's firmware metrics
# logged at 10 Hz (gpu_thermal_log.py, the idle GPUs as coolant thermometers) and, on the host, the BMC's sensors
# (ipmi_log.sh, started by hand: sudo projects/benchmarking/mre/ipmi_log.sh). -> results/stop/thermal, then
# stop_thermal.py --analyse.
#   idle 30 min | gemm_pb 900 s (HIP 4, f5) | gemm_lp 900 s | read1g 600 s | 300 s idle
#   | gemm_pb on HIP 4 (f5) and HIP 6 (e5) at once, 900 s | idle 30 min
# Each single run cools first (stop_longsets: until the socket temperature stops falling, at most 300 s).
# Start from projects/benchmarking/mre:  tmux new-session -d -s thermal "$(pwd)/results/stop/logs/chain_thermal.sh"
cd "$(dirname "$0")/../../.."
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
L=results/stop/logs
N=thermal
O=${OUT_DIR:-results/stop/thermal}
IDLE=${IDLE_S:-1800}
mkdir -p $O
fail() { echo "FAILED: $1 ($(date -u +%T))" > $L/chain_${N}_done.txt; for b in f5 e5; do pkill -INT -f "pm_sampler --bdf 0000:$b:00.0"; done; exit 1; }
amd-smi process > $L/amd_smi_before_$N.txt 2>&1
python3 node_idle.py --gpus all > $L/idle_before_$N.txt 2>&1 || fail "the node is busy at the start (idle_before_$N.txt)"

python3 gpu_thermal_log.py --out $O/gpus > $L/gpu_thermal_$N.log 2>&1 &
GLOG=$!
python3 node_watch.py --out $O/watch > $L/watch_$N.log 2>&1 &
WATCH=$!
trap 'kill -INT $GLOG $WATCH 2>/dev/null' EXIT
P=$O/phases.txt
echo "# phase start_wall end_wall (s since the epoch)" > $P
phase() { local name=$1; shift; local a; a=$(date +%s.%N); "$@"; local rc=$?; echo "$name $a $(date +%s.%N)" >> $P; return $rc; }
ipmi_age() { [ -s $O/ipmi.csv ] && echo $(( $(date +%s) - $(stat -c %Y $O/ipmi.csv) )) || echo none; }
echo "chain_$N start $(date -u +%FT%TZ), ipmi.csv age at start: $(ipmi_age) s" > $L/chain_${N}_times.txt

one() { HIP_VISIBLE_DEVICES=$1 python3 stop_longsets.py --kernel $2 --seconds $3 --rep ${4:-0} --scale ${5:-1} --out $O >> $L/thermal_hip$1.log 2>&1; }

phase idle_base sleep $IDLE
echo "ipmi.csv age after the idle baseline: $(ipmi_age) s" >> $L/chain_${N}_times.txt
phase gemm_pb one 4 gemm_pb 900 || fail "gemm_pb (thermal_hip4.log)"
phase gemm_lp one 4 gemm_lp 900 || fail "gemm_lp (thermal_hip4.log)"
phase read1g one 4 read1g 600 || fail "read1g (thermal_hip4.log)"
phase idle_mid sleep 300
# --scale 0.001: a cooling check of about 1 s, so both start together (--scale 0 leaves no cooling record)
pair() { one 4 gemm_pb 900 1 0.001 & local a=$!; one 6 gemm_pb 900 1 0.001 & local b=$!; wait $a && wait $b; }
phase gemm_pb_pair pair || fail "gemm_pb pair (thermal_hip4.log, thermal_hip6.log)"
phase idle_tail sleep $IDLE

amd-smi process > $L/amd_smi_after_$N.txt 2>&1
kill -INT $GLOG $WATCH; wait $GLOG $WATCH
echo "end $(date -u +%FT%TZ), ipmi.csv age at the end: $(ipmi_age) s" >> $L/chain_${N}_times.txt
python3 stop_thermal.py --analyse --out $O > $L/thermal_analysis.log 2>&1 || fail "analysis (thermal_analysis.log)"
echo "CHAIN_${N} DONE ($(date -u +%T))" > $L/chain_${N}_done.txt
