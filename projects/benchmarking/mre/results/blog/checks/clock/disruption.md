# Does reading the clock disturb running work? (MI355X, driver retest)

amdgpu 6.19.14.31400100, kernel 5.15.0-142-generic. `AMDSMI Tool: 26.5.0+2b22ab01 | AMDSMI Library version: 26.5.0 | ROCm version: 7.14.0 | amdgpu version: 6.19.14.31400100 | ionic version: N/A`
Target GPU 0000:65:00.0 (amd-smi 2); torch test process on HIP device 0.

`l2probe_all.hip` on the target walks a 1 MiB L2-resident ring on one thread and reports every walk over 1.3x the median: an L2 clear makes a walk 2-3x slower, a 0.75 ms suspension about 1.8x. Each trigger fires 10 times, 3 s apart; a trial is disturbed when a slow walk starts between the trigger's start and 1 s after it ends. The control fires nothing, so its rate is the chance of a background event (other processes on the node) landing in the window.

| trigger | command | disturbed trials | median worst slowdown | call s (median) | slow walks outside trials | processes that opened /dev/kfd |
|---|---|---|---|---|---|---|
| control | `control` | 0 / 10 | - | 0.000 | 0 | 0 |
| smi_list | `amd-smi list --json` | 0 / 10 | - | 0.223 | 0 | 0 |
| smi_metric | `amd-smi metric -g 2 --clock --json` | 0 / 10 | - | 0.227 | 0 | 0 |
| smi_version | `amd-smi version` | 0 / 10 | - | 0.216 | 0 | 0 |
| smi_process | `amd-smi process --json` | 0 / 10 | - | 0.255 | 0 | 0 |
| torch_exit_other_gpu | `/opt/venv/bin/python3 -c import torch; torch.zeros(1, device` | 10 / 10 | 3.62x | 1.439 | 0 | 10 |
| sysfs_gpu_metrics | `sysfs_gpu_metrics` | 0 / 10 | - | 0.001 | 0 | 0 |
| sysfs_pm_metrics | `sysfs_pm_metrics` | 0 / 10 | - | 0.013 | 0 | 0 |

**Reading:** the torch process, which opens /dev/kfd on another GPU and exits, disturbed 10 of 10 trials, so the probe detects the preemption and the driver still preempts every GPU when a process with a KFD context exits. No amd-smi subcommand disturbed a trial or appeared in /sys/class/kfd/kfd/proc: this AMD SMI no longer opens /dev/kfd for these subcommands, so reading the clock with it no longer interrupts running work. Reading the gpu_metrics and pm_metrics sysfs files disturbed nothing.

`amd-smi monitor -p -u -w 1`, run for 6 s, three times: slow walks in the 1.5 s after it starts, during the rest of the run, and in the 1 s after it exits.

| run | samples printed | at start | during | at exit |
|---|---|---|---|---|
| 0 | 6 | 0 | 0 | 0 |
| 1 | 6 | 0 | 0 | 0 |
| 2 | 6 | 0 | 0 | 0 |

K4 (blog_checks.k4): the power-bound GEMM in graph replay, 5 s blocks alternating quiet and `amd-smi metric` once a second.

- Mean replay per dispatch: quiet 221.827 us, polling 221.747 us (-0.04%).
- Longest replay per dispatch: quiet 224.6 us, polling 222.6 us (30 calls, 0.23 s each).
- Firmware sampler over the run: 1445 MHz, 1350 W.

Old driver (amdgpu 6.16.6, AMD SMI 26.2.0; amd_smi_l2_clear_issue.md and checks/summary.md): every `amd-smi list` was followed by a 2.5-2.9x walk; `amd-smi process` caused none; polling `amd-smi metric` once a second stretched the longest replay from 353 to 585 us per dispatch.
