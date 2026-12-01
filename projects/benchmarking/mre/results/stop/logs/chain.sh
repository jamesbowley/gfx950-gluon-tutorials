#!/bin/bash
cd "$(dirname "$0")/../../.."
L=results/stop/logs
amd-smi process > $L/amd_smi_before.txt 2>&1
HIP_VISIBLE_DEVICES=4 python3 stop_long.py --reps 3 > $L/long_gpuA.log 2>&1
HIP_VISIBLE_DEVICES=4 python3 stop_cooldown.py --reps 2 > $L/cooldown_gpuA.log 2>&1
HIP_VISIBLE_DEVICES=4 python3 stop_tune.py --reps 2 > $L/tune_gpuA.log 2>&1
HIP_VISIBLE_DEVICES=6 python3 stop_long.py --reps 1 --rep0 3 > $L/long_gpuB.log 2>&1
amd-smi process > $L/amd_smi_after.txt 2>&1
echo CHAIN DONE > $L/chain_done.txt
