Draft comment for https://github.com/ROCm/rocm-systems/issues/17073 (not posted).

---

Retested on the same MI355X node with ROCm 7.14, AMD SMI 26.5.0 and amdgpu 6.19.14.

The reproducer now reports every lap over 1.3 times the median, so a suspension without an L2 clear also
shows. Each command ran 10 times while the probe was running:

| command | trials followed by a slow lap | appeared in /sys/class/kfd/kfd/proc |
|---|---|---|
| `amd-smi list --json` | 0 / 10 | no |
| `amd-smi metric -g 2 --clock --json` | 0 / 10 | no |
| `amd-smi version` | 0 / 10 | no |
| `amd-smi process --json` | 0 / 10 | no |
| `amd-smi monitor -p -u -w 1` (6 s, 3 runs) | none at start, while running or at exit | no |
| a torch process that opens another GPU and exits | 10 / 10 (laps up to 3.6x) | yes |

Polling `amd-smi metric` once a second during a GEMM no longer stretches replays either (longest replay
222.6 us per dispatch while polling, 224.6 us without).

So with AMD SMI 26.5.0 the `amd-smi` commands no longer open `/dev/kfd` and no longer disturb running work.
The driver behaviour is unchanged: any process with a KFD context that exits still preempts every busy GPU
of the node and leaves L2 empty.
