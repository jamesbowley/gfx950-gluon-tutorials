#!/bin/bash
# First run of the blog sweep, started while the other scripts were written: input fills on physical GPU 6
# (HIP 6, 0000:e5:00.0), with the node loggers. The chain (chain_blog1.sh) repeats the step and skips it.
cd "$(dirname "$0")/../../.."
L=results/blog/logs
python3 blog_common.py --idle 0000:e5:00.0 --free-gb 20 > $L/idle_before_fills.txt 2>&1 || { echo "FAILED: busy" > $L/fills_done.txt; exit 1; }
python3 gpu_thermal_log.py --out results/blog/node/thermal_fills > $L/thermal_fills.log 2>&1 &
TH=$!
python3 node_watch.py --out results/blog/node/watch_fills > $L/watch_fills.log 2>&1 &
NW=$!
echo "fills start $(date -u +%FT%TZ)" > $L/fills_times.txt
HIP_VISIBLE_DEVICES=6 python3 blog_fills.py > $L/fills.log 2>&1
rc=$?
echo "fills end $(date -u +%FT%TZ) rc $rc" >> $L/fills_times.txt
kill -INT $TH $NW; wait $TH $NW
echo "FILLS DONE rc $rc ($(date -u +%T))" > $L/fills_done.txt
