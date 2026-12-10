#!/bin/bash
# PMFW 04.86.18.00, amdgpu 6.19.14: the power_limit set again, then the wake test
cd /home/jbowley/repos/gfx950-gluon-tutorials/projects/benchmarking/mre
HIP_VISIBLE_DEVICES=2 python3 power_limit.py --calibrate --out results/stop/power_limit_fw26
HIP_VISIBLE_DEVICES=2 python3 power_limit.py --out results/stop/power_limit_fw26
python3 idle_wake.py --ours 2 --other 7 --out results/stop/power_limit_fw26/wake
