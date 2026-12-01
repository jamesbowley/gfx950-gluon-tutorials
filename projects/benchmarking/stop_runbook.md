# Runbook: the "when to stop timing" experiment on another machine

Instructions for an agent repeating the stopping-time study on a new gfx950 machine (MI355X or
MI350X). Follow them in order. Do not change the scripts: results must be comparable with the
first machine's. If something fails, stop and report it with the log; do not work around it.

## What the experiment is

It measures how a kernel's time per dispatch, power, clock and temperature evolve over long
back-to-back runs, how the GPU recovers after idle gaps, and whether short measurements rank
GEMM configs correctly. All the timing uses CUDA/HIP graphs of at least 4 ms, with an event after
every replay (`mre/timing_common/boundary.py`), and the 1 ms firmware sampler
(`mre/timing_common/pm_sampler.py`, reads `/sys/bus/pci/devices/<bdf>/pm_metrics`, no root).

| Phase | Script | What it does | Time |
|---|---|---|---|
| 0 | `mre/stop_event_ab.py` | does an event per 4 ms replay change the time (1 s windows with and without) | ~8 min |
| 1 | `mre/stop_long.py` | 300 s per run from a cool GPU, 6 kernels x 3 runs, plus 1 run each on a second GPU | ~4 h |
| 2 | `mre/stop_cooldown.py` | hot GPU: idle gaps of 0 to 60 s then re-entry; cooling curves; kernel switches | ~1.8 h |
| 3 | `mre/stop_sim.py` | CPU only: replays phase 1 and 2 data through stopping rules | ~5 min |
| 4 | `mre/stop_tune.py` | AITER GEMM config sweep (36 + 18 configs), references and tuner-like runs | ~1.3 h |

Kernels (`mre/stop_common.py`): `gemm_pb` (4096 x 4096 x 8192, power-bound), `gemm_lp`
(2048 x 2048 x 8192, 64 tiles), `gemm_short` (2048 x 2048 x 1024, 128 x 128 tile), `skinny64`
(M = 64, N = 65536, K = 8192), `read1g` (1 GiB read), `read64` (64 MiB read). Inputs rotate over
max(8, ceil(256 MiB / D) + 2) sets; a 256 MiB read after allocation.

## 1. Get the code

The scripts were written on the MI350X machine (`gbt350-odcdh5-wbd2`). Bring these files over
from it, at the same paths under `projects/benchmarking/` (via git if they have been committed
and pushed, otherwise by copying):

- new: `mre/stop_common.py`, `mre/stop_event_ab.py`, `mre/stop_long.py`, `mre/stop_cooldown.py`,
  `mre/stop_sim.py`, `mre/stop_tune.py`, `mre/timing_common/boundary.py`
- changed: `mre/timing_common/graph_time.py` (adds `size_graph`, `converged` and the `stop=`
  option), `mre/timing_common/kernels.py` (`make_skinny` takes `group_size_m` and `schedule`)

Check: `cd projects/benchmarking/mre && python3 -c "import stop_common, stop_long, stop_cooldown, stop_tune, stop_sim; from timing_common import boundary, graph_time; graph_time.size_graph; print('ok')"`

**Note (MI355X, `smci355-ccs-aus-m01-29`, 2026-11-25).** The MI350X originals could not be brought
over, so these files were written again on the MI355X machine from this runbook's description.
They keep the runbook's command lines, run counts, output files and summary tables, but the
internals the runbook does not state are new choices, documented in each script's docstring:
- the gap list and durations in `stop_cooldown.py`;
- the rule set in `stop_sim.py`;
- the config grid and durations in `stop_tune.py`;
- the steady-state, settling and %/C definitions in `stop_common.py`.

The MI355X results therefore follow the same method but are not guaranteed to match the MI350X
numbers in detail. Before comparing the two machines, diff the scripts against the MI350X
originals. If they differ, rerun one machine with the other machine's scripts.

The MI355X firmware (table 0x14) reports only two of the eight `XcdTemperature` entries and four
of the eight `HbmTemperature` entries. The others read 0 and become NaN.

Everything below runs from `projects/benchmarking/mre/`.

## 2. Environment checks (stop if any fails)

1. **Python, torch, Triton, AITER.** torch with ROCm must see the GPUs:
   `python3 -c "import torch; print(torch.__version__, torch.cuda.device_count())"`.
   Triton must be the repo's build (the Gluon AITER kernel needs it). AITER is loaded by path from
   `$AITER_REPO` (default `~/repos/aiter`); the first study used commit `2273f00f72`. Check:
   `python3 -c "from timing_common import kernels; import os; print(os.path.exists(kernels.AITER_GEMM))"`
   must print `True`. If Python is not `python3` on this machine, use whatever runs torch; the
   scripts start their children with the same interpreter.
2. **Record the environment** in `results/stop/logs/environment.txt`: hostname, GPU model
   (`amd-smi static --asic | grep -m1 MARKET`), power limit (`amd-smi metric --power`), ROCm,
   torch and Triton versions, AITER commit (`git -C $AITER_REPO rev-parse --short HEAD`, add
   `-c safe.directory='*'` if git complains).
3. **Pick two GPUs that are idle and stay idle.** `amd-smi process` must show no processes on
   any GPU, and nobody else may use the node during the runs (another job ruined an earlier
   sweep). The study keeps the neighbouring GPUs idle: never run two phases at once.
4. **HIP and amd-smi number GPUs differently.** The scripts use `HIP_VISIBLE_DEVICES=<HIP index>`
   and find the PCI address themselves. Note which PCI address each HIP index is:
   `python3 -c "import torch; [print(i, '%04x:%02x:%02x.0' % (p.pci_domain_id, p.pci_bus_id, p.pci_device_id)) for i in range(torch.cuda.device_count()) for p in [torch.cuda.get_device_properties(i)]]"`.
   Call them GPU A (main) and GPU B (second). On the MI355X machine used before
   (`smci355-ccs-aus-m01-29`), HIP 4 (`0000:f5:00.0`) was the usual GPU.
5. **Firmware metrics.** The decoder accepts metrics table versions 0x14 (MI355X) and 0x15
   (MI350X). A 10 s dry run (step 3) fails with "pmmetrics version" otherwise: stop and report.
6. **Disk.** At least 5 GB free (`df -h .`). Final results are under 1 GB; raw sampler files of
   about 400 MB exist briefly per run.

## 3. Dry runs (about 20 min; outputs in /tmp, then delete them)

Replace `A` with GPU A's HIP index.

```bash
mkdir -p results/stop/logs
HIP_VISIBLE_DEVICES=A python3 stop_long.py --reps 1 --kernels gemm_pb,read64 --seconds 10 --out /tmp/stop_long_test
HIP_VISIBLE_DEVICES=A python3 stop_cooldown.py --reps 1 --scale 0.05 --out /tmp/stop_cool_test
HIP_VISIBLE_DEVICES=A python3 stop_tune.py --reps 1 --scale 0.1 --out /tmp/stop_tune_test
```

Expected:
- `stop_long`: two lines `[i/2] ... replays`; the table prints NaN (a 10 s run has no 60 s steady
  state). That is fine. Check the temperatures:
  ```bash
  python3 -c "
  import glob, numpy as np, stop_common as sc
  p = sc.load_pm(sorted(glob.glob('/tmp/stop_long_test/*_pm.npz'))[0])
  print('XCD C', np.nanmax(p['xcd_c']), 'socket C', np.nanmax(p['socket_c']), 'limit W', p['limit_w'][0])"
  ```
  Both temperatures must be plausible degrees C (30 to 110) and the limit the board's power
  limit in W (1,400 on MI355X, 1,000 on MI350X). If
  `xcd_c` reads below 1 or above 200, the per-die temperature scaling differs on this firmware:
  stop and report.
- `stop_cooldown`: 9 runs, then tables "Re-entry after an idle gap", "Cooling", "Kernel switches".
- `stop_tune`: 6 runs, then reference and rule tables for `square` and `m64`. Every config must
  compile; an assertion in `check()` or a compile error means the stack differs: stop and report.

Then `rm -rf /tmp/stop_long_test /tmp/stop_cool_test /tmp/stop_tune_test`.

## 4. The full run (about 7.5 h, unattended)

Phase 0 first (about 8 min), then the chain. Set `A` and `B` to the HIP indices of step 2.4 in
both places.

```bash
A=4; B=6   # HIP indices of GPU A and GPU B
HIP_VISIBLE_DEVICES=$A python3 stop_event_ab.py > results/stop/logs/event_ab.log 2>&1
cat > results/stop/logs/chain.sh <<EOF
#!/bin/bash
cd "\$(dirname "\$0")/../../.."
L=results/stop/logs
amd-smi process > \$L/amd_smi_before.txt 2>&1
HIP_VISIBLE_DEVICES=$A python3 stop_long.py --reps 3 > \$L/long_gpuA.log 2>&1
HIP_VISIBLE_DEVICES=$A python3 stop_cooldown.py --reps 2 > \$L/cooldown_gpuA.log 2>&1
HIP_VISIBLE_DEVICES=$A python3 stop_tune.py --reps 2 > \$L/tune_gpuA.log 2>&1
HIP_VISIBLE_DEVICES=$B python3 stop_long.py --reps 1 --rep0 3 > \$L/long_gpuB.log 2>&1
amd-smi process > \$L/amd_smi_after.txt 2>&1
echo CHAIN DONE > \$L/chain_done.txt
EOF
chmod +x results/stop/logs/chain.sh
cat results/stop/logs/chain.sh      # check the indices were filled in
nohup results/stop/logs/chain.sh > results/stop/logs/chain.out 2>&1 &
```

Monitoring: check the logs every 20 to 30 min (`grep -v Warn results/stop/logs/*.log | tail`).
`stop_long` prints one line per run (about 10 min each, including up to 5 min of cooling first);
`stop_cooldown` and `stop_tune` likewise. Scripts skip runs whose `.json` exists, so if the chain
dies, fix the cause, delete the half-written files of the failed run (any `*_pmraw.npz` and that
run's files) and start the chain again: it resumes. Check `amd-smi process` from time to time: if
another process appears on the node, note when, and rerun the runs that overlapped it (delete
their `.json`).

## 5. Analysis (CPU only, after the chain)

```bash
python3 stop_event_ab.py --summary
python3 stop_long.py --summary
python3 stop_cooldown.py --summary
python3 stop_sim.py
python3 stop_tune.py --summary
```

Outputs (all under `results/stop/`):

| File | Contents |
|---|---|
| `event_ab/summary.md` | event per replay against none: difference per kernel |
| `long/summary.md`, `long/long.png` | per run: steady time, early offsets (50 ms-1 s, 1-10 s, 10-60 s), settling time, power, PPT, clocks, temperatures, %/C |
| `cooldown/summary.md`, `cooldown/cooldown.png` | re-entry ramp per gap, cooling time constants, kernel switches |
| `sim/summary.md`, `sim/rules.png`, `sim/choices.json` | error against cost for every rule, cold and hot starts, re-entry; the cheapest rule per tolerance |
| `tune/summary.md` | per shape: reference ranking, then per condition and rule: error, Kendall tau, regret, cost |

## 6. What to hand back

1. The whole `results/stop/` directory (under 1 GB), including `logs/`.
2. `results/stop/logs/environment.txt` and the PCI addresses of GPUs A and B.
3. A short report:
   - the GPU model and power limit;
   - from `long/summary.md`: which kernels sit at the power limit (PPT near 1), and each
     kernel's 1-10 s and 10-60 s offsets and settling time;
   - from `cooldown/summary.md`: after which gap the re-entry ramp appears, and the "after 50 ms"
     column;
   - from `sim/summary.md`: the "Cheapest rule within the tolerance" tables for cold and hot;
   - from `tune/summary.md`: regret and tau of `fixed 0.1 s`, `fixed 0.25 s`, `fixed 1 s`,
     `drift 0.25%` and two-stage, cold and preheat;
   - anything unexpected (failed runs, other processes on the node, values that look wrong).

## Known behaviour (not errors)

- Many `Warning` lines from Triton and numpy `RuntimeWarning` (mean of empty slice) in logs and
  summaries are expected.
- One HBM stack's temperature may read an invalid value; the scripts turn it into NaN.
- An event per 4 ms replay costs about 4 us of GPU time each (0.03 to 0.15%; phase 0). It is
  constant within a run, and phases 1 and 2 compare each run with itself.
- Different GPUs differ by up to 17%: compare only within one GPU.
