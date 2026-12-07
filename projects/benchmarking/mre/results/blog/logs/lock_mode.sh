#!/bin/bash
# One clock mode of the blog sweep's clock-cap experiment on physical GPU 6 (amd-smi 6, HIP 6, 0000:e5:00.0).
# Set the mode by hand first (amd-smi, as root), then:   results/blog/logs/lock_mode.sh <label>
# e.g. sclk2000 after `amd-smi set -g 6 -L sclk max 2000`. This script never changes a clock: it prints the state
# it finds in sysfs, runs blog_lock.py (about 6 min) with the node loggers, and prints the summary.
set -u
cd "$(dirname "$0")/../../.."
label=${1:?usage: lock_mode.sh <label>}
BDF=0000:e5:00.0
L=results/blog/logs
echo "== $(date -u +%FT%TZ) mode $label on $BDF"
echo "perf level: $(cat /sys/bus/pci/devices/$BDF/power_dpm_force_performance_level)"
sed -n '/OD_SCLK/,/^[A-Z]/p' /sys/bus/pci/devices/$BDF/pp_od_clk_voltage | head -3
python3 blog_common.py --idle $BDF --free-gb 20 || { echo "GPU busy or disk full: not run"; exit 1; }
python3 gpu_thermal_log.py --out results/blog/node/thermal_lock_$label > $L/thermal_lock_$label.log 2>&1 &
TH=$!
python3 node_watch.py --out results/blog/node/watch_lock_$label > $L/watch_lock_$label.log 2>&1 &
NW=$!
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
HIP_VISIBLE_DEVICES=6 python3 blog_lock.py --label "$label" > $L/lock_$label.log 2>&1
rc=$?
kill -INT $TH $NW; wait $TH $NW
echo "$label rc $rc $(date -u +%FT%TZ)" >> $L/lock_times.txt
grep "^\[" $L/lock_$label.log
echo "summary: results/blog/lock/summary.md"
exit $rc
