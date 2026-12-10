**Repository:** [ROCm/amdsmi](https://github.com/ROCm/amdsmi/issues) (component: amd-smi)

**Title:** [MI355X] `amd-smi list` disrupts running work on every busy GPU and clears L2; please document it and avoid it

## Description

On MI355X, running `amd-smi list` clears L2 on every GPU that has work running, including GPUs being used by other users and other containers. `amd-smi list` opens `/dev/kfd`, and when a process that opened `/dev/kfd` exits, the kernel driver preempts all running work on every GPU that process had access to. That work resumes with an empty L2. The process doesn't need to have used those GPUs at all.

Anything that polls `amd-smi list` therefore clears L2 periodically, at its polling interval. A monitoring agent that polls every 10 seconds clears L2 on all busy GPUs every 10 seconds.

Users run `amd-smi list` to see which GPUs exist or are free, and nothing suggests it has side effects. I couldn't find this behaviour documented anywhere in the AMD SMI or ROCm documentation.

The underlying behaviour is in the kernel driver (KFD), and it could be fixed there. But driver fixes take a long time to reach deployed machines, and many machines will keep running affected drivers for years. AMD SMI is where users meet this behaviour, so it's where they need to be warned about it, and where the most common trigger can be removed on every driver version.

## Impact

Each run of `amd-smi list` does two things on every busy GPU, including GPUs the command never used:

- **It pauses running kernels for 0.7 to 0.8 ms.** A kernel is suspended in the middle of its execution and then resumes.
- **It leaves L2 empty.** Kernels then have to refetch their working set. In the reproducer below, a pass over a 1 MiB L2-resident buffer takes 2.0–3.0 ms instead of 0.9 ms. There is also an unexpected side effect for non-temporal loads. Normally they reuse only the lowest-priority lines of each L2 set, so streamed data doesn't stay in L2. After a clear they fill the empty L2 instead, and the streamed data then stays, because later non-temporal loads don't push it out. We saw up to 30 MiB of the 32 MiB of L2 holding streamed data that was hit again on later passes. A kernel that streams with only non-temporal loads therefore changes speed after a clear, by 0.8–3.2% in our benchmark.

In benchmarks this shows up as an outlier sample at every poll, and as changes of level in kernels that stream with non-temporal loads.

## Where this becomes a problem

- **Fleet and cluster monitoring.** Agents and schedulers that poll `amd-smi list` to track GPU occupancy disrupt every job on the machine at their polling interval.
- **Other users querying `amd-smi`.** Anyone on a shared machine who runs `amd-smi list` to check whether GPUs are free disrupts everyone else's work.
- **Scripts and cron jobs.** Site scripts that record GPU activity with `amd-smi list` do the same each time they run.
- **Other GPU jobs ending.** The same disruption happens whenever any GPU job ends, on every GPU the job had access to, not just the GPU it ran on. A job that only used one GPU still disrupts work on all the others when it exits, and setting `HIP_VISIBLE_DEVICES` or `ROCR_VISIBLE_DEVICES` doesn't prevent it. AMD SMI can't fix this part. If this issue is accepted, we'll raise it with the driver team to see whether it can be fixed in the driver too.

## Environment

- AMD Instinct MI355X (gfx950)
- ROCm 7.1.1, AMD SMI 26.2.0
- amdgpu DKMS driver 6.16.6, default module parameters except `amdgpu.noretry=1`
- Ubuntu 22.04, Linux 5.15

## Minimal reproducer

Attached: `l2probe.hip` and `run.sh`.

### How it works

`l2probe.hip` detects when L2 is cleared. It runs a single GPU thread that repeatedly walks a 1 MiB buffer arranged as a ring: each 128-byte cache line holds the index of the next one, so one lap visits all 2048 lines. Each load's address comes from the previous load's result, so the loads can't overlap, and a lap takes 2048 times the latency of one load. The buffer fits in L2, so a lap normally takes about 0.9 ms. If L2 is cleared, the next lap has to fetch from HBM and takes 2–3 times as long. The thread times every lap with `wall_clock64()` (a constant 100 MHz clock, independent of GPU clock frequency) and stores the results in device memory. After the run, the host prints every lap that took more than twice the median, with its wall-clock time. Only one thread runs, so the probe itself barely loads the GPU.

`run.sh` runs the probe for 35 seconds and runs a test command at every wall-clock second ending in 4. Clears caused by the command then show up at :x4, separate from any background activity on the machine.

### Steps

```bash
hipcc -O2 -o l2probe l2probe.hip
./run.sh 'amd-smi list --json'
```

### Expected and actual results

Expected: `amd-smi list` is a read-only query and has no effect on running work.

Actual: every run of `amd-smi list` is followed by a slow lap, meaning L2 was cleared. This is an excerpt, with lines from unrelated background activity removed:

```
  04:17:24.006  running: amd-smi list --json
  04:17:34.015  running: amd-smi list --json
  04:17:44.035  running: amd-smi list --json
37635 walks. Typical walk 937 us, first (cold-cache) walk 3272 us.
Walks more than 2x slower than typical:
  04:17:24.279    2493 us  (2.7x)
  04:17:34.211    2466 us  (2.6x)
  04:17:44.255    2739 us  (2.9x)
```

`amd-smi process --json`, which doesn't open `/dev/kfd`, caused no slow laps in the same test.

## Requests

- **Document it.** Say in the AMD SMI documentation and in `amd-smi list --help` that the command briefly preempts running work on every GPU and clears L2, and that monitoring tools shouldn't poll it. The same warning applies to any other subcommand that opens `/dev/kfd`.
- **Avoid opening `/dev/kfd` in `amd-smi list`**, if it isn't strictly needed. `amd-smi process` gets by without it. That would remove the most common trigger on every driver version, including ones that are never updated.
- **Check the other subcommands and library calls** for `/dev/kfd` use, and list the ones that open it, so monitoring tools can avoid them.
- **Give monitoring tools a safe alternative** for tracking GPU occupancy and topology without opening `/dev/kfd`, and recommend it in the documentation.

## Workarounds

- Don't poll `amd-smi list`. Cache its output: it only changes when GPUs are repartitioned.
- For occupancy, use `amd-smi process --json`, or read `/sys/class/kfd/kfd/proc` directly. Neither opens `/dev/kfd`.

## Update, 2026-12-10: AMD SMI 26.5.0, amdgpu 6.19.14

Retested on the same MI355X node with ROCm 7.14, AMD SMI 26.5.0 and amdgpu 6.19.14
(`mre/blog_disrupt.py`, results in `mre/results/blog/checks/clock/disruption.md`). The probe now reports
every walk over 1.3 times the median, so a suspension without an L2 clear also shows.

- `amd-smi list`, `metric`, `version` and `process` disturbed 0 of 10 trials each, and none of them
  appeared in `/sys/class/kfd/kfd/proc`. `amd-smi monitor -w 1` disturbed nothing at its start, while
  running or at its exit. Polling `amd-smi metric` once a second during a GEMM no longer stretches
  any replay (longest 222.6 us per dispatch polling, 224.6 us quiet).
- A torch process that opens another GPU and exits still disturbs every trial (10 of 10, walks up to
  3.6 times the median). The driver behaviour is unchanged; AMD SMI no longer triggers it.

So on AMD SMI 26.5.0 the `amd-smi` part of this issue is fixed. The "other GPU jobs ending" part remains.
