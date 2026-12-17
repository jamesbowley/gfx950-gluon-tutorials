# MI455X agent handoff: BF16 supporting comparisons

Work in `gfx12-gluon-tutorials/projects/benchmarking/mres` on the MI455X host. Figures 6 and 7 are
already done in BF16 ([the cold-start and pause handoff](MI455X_BF16.md), `results/blog_bf16/`).
This handoff covers the other MI450 numbers in the [draft](README.md), which all come from FP16
GEMM runs. Replace each with a BF16 measurement or tell us it should be cut. Keep the old FP16
results and run directories intact, and return results even when they disagree with the draft.

Job numbers follow [the BF16 update plan](BF16_UPDATE_PLAN.md#mi455x-what-to-run-besides-boost).

| Job | Draft claim it replaces | GPUs | Estimate |
|---|---|---|---|
| 0. Preflight | (checks the two kernels before anything else) | 1 | 7 min 20 s |
| 1. Profilers | Table 3, MI450 row: 15 to 16% less, 1.9 to 3.0 times as long | 1 | 5 min |
| 2. Input data | All-zero inputs report 33% less time | 1 | 9 min |
| 3. Neighbors and flush | +2.8% after a power-bound GEMM; +3.6% with a 384 MiB read; 3.7% less after a read | 1 | 10 min |
| 4. Fabric clock under a cap | A capped stripped kernel's fabric clock: 1,727 vs. 1,389 MHz | 1 | about 15 min |
| 5. Repeatability and allocations | Table 7, MI450 column, first two rows | 1 | about 40 min |
| 6. Known work reduction | 21 of 21 pairs, 2.8 to 3.3% less time | 1 | about 35 min |
| 7. Window accuracy | Cold vs. hot median 0.17%; Table 9 caption (0.35% and 0.17%) | 1 | about 75 min |
| 8. Device spread | Table 7, GPU row: 1.5% and 3.6% | 4 | about 20 min |

Jobs 0 to 7 run back to back on one GPU, about 3¼ h in total; job 8 needs all four GPUs together.
Only jobs 0 to 3 have a measured budget; the others are estimated from each script's protocol.
If a job cannot run, skip it and say so; we will cut its claim.

**Not needed:** the empty-kernel floor (1.24 µs), the 384 MiB cache size, the writing-flush result
(read and store tests) and the 0.4 ms read-replay delay. Drop the 5.1 ms GEMM replay delay; it is
not rerun.

## Before booking: make the harness BF16-safe

Spec changes alone are not enough. Make these changes and commit them before any GPU time:

- `common/study.py`: `gemm_pb_bf16` exists (4096×4096×8192, v8). Add `gemm_lp_bf16`, 2048×2048×8192,
  v8, `dtype="bfloat16"`. Keep `gemm_pb` and `gemm_lp` unchanged for reproducing FP16 results.
  Below, **large** is `gemm_pb_bf16` and **small** is `gemm_lp_bf16`.
- `session.py`: `gemm_ring` calls `kernels.gemm_tensors` without a dtype (FP16 default). Pass the
  spec's dtype. Add the BF16 names to `NEIGHBOURS`, `OVERRIDES` and the `defaults` table, and make
  the heavy neighbor (line 415, `"gemm_pb"`) and the `kfd` pair (line 782) use `gemm_pb_bf16`.
- `session.py` caps: add `gemm_pb_bf16` to `CAPS` (same `[None, 1000, 1250, 1600]` as `gemm_pb`).
  `set_sclk_max` and `reset_clocks` call `sudo amd-smi` on the GPU index in `GPU_LOCK_GPUS`, so the
  user running the job needs passwordless sudo for `amd-smi set` and `amd-smi reset`. Test both
  once on the locked GPU and check `pp_od_clk_voltage` before the run. Job 4 runs only through
  `cap_guard.sh` (see [Removing the cap](#removing-the-cap-before-anyone-elses-job)).
- `methods/gemm.py::make_set` hard-codes FP16 for A, B and C. Pass a dtype through
  `methods/ours.py` and the workers of `direction.py` and `compare_run.py --episodes`. Make the
  v8 shapes in `direction.SHAPES` and `compare_run.EP_SHAPES` BF16.
- Output: write everything under `results/blog_bf16/nonboost/<attempt>/<job>/`, including traces,
  generated variants (`session.GEN`, which `--out` does not redirect) and reports. Redirect the
  fixed paths in `check_kernels.py` (`OUT` and the stage 0 report), `alloc_nested.py`,
  `alloc_results.py`, `direction.py`, `compare_run.py`, `episodes_results.py` and `parts_mi450.sh`.
  An old JSON in a reused directory makes a job skip silently. Give smoke runs their own path.
- Before capture, every job checks the actual A, B and C dtypes, that the disassembly uses BF16
  MFMA instructions with FP32 accumulation, and the first launch against FP32 matmul.
- Keep each protocol's seeds, allocations and buffer counts. For these v8 shapes the reference uses
  eight whole sets, one initial 384 MiB read and events around graph replays.

## Running

Reserve the node with `gpu-lock` as `run_bf16_mi455x.sh` does, and run inside **tmux** so a
dropped connection does not stop the job (`setsid nohup` also works):

```bash
tmux new-session -d -s bf16sup "bash run_bf16_supporting_mi455x.sh 2>&1 | tee -a results/blog_bf16/nonboost/run.log"
tmux attach -t bf16sup        # Ctrl-b d to detach again
```

Write `run_bf16_supporting_mi455x.sh` along the lines of `run_bf16_mi455x.sh`: one whole-node
`gpu-lock -v` reservation, `gpu-lock -g 0` for each GPU step, `MRES_GPU_BDF=0001:01:00.0`, a
timestamp before and after each job, and skip any job whose result JSON exists so a rerun resumes.
Use the same idle GPU at default settings for jobs 0 to 7. Under the lock, record the BDF, IFWI
product, CPU model, power limit, PMFW, driver, ROCm, PyTorch, Triton and git revisions. Do not query
AMD SMI while timing. The one exception is job 4, which sets the cap with `amd-smi` before each block,
as the FP16 run did; nothing else may run on the node during it.

### Removing the cap before anyone else's job

The node is shared and other users' jobs are queued behind ours, so the GPU must be back at its
default clocks before our reservation ends, however job 4 ends. `session.py` resets the clocks when a
session finishes, but not if the process is killed. Use all of the following:

1. **Wrap job 4 in `cap_guard.sh`** (below), inside the reservation. It refuses to start unless the
   GPU is at its defaults and passwordless `sudo amd-smi` works. On any exit, including Ctrl-C,
   SIGTERM, SIGHUP and its own time limit, it resets the clocks and checks in sysfs that they are
   back to default, retrying up to five times. It does not trust `amd-smi`'s exit status: on MI355X
   `amd-smi reset -c` reported the overdrive reset as unsupported, although the cap was cleared.
2. **Time limit.** `cap_guard.sh` stops the job after 40 min (about 15 min expected) so the restore
   runs while we still hold the lock. If `gpu-lock` has a reservation limit, request at least twice
   the remaining run time.
3. **Backstop.** A process cannot catch SIGKILL. `cap_guard.sh` starts a detached watchdog in its own
   session; if the guard dies without logging a successful restore, the watchdog kills the job (which
   would otherwise keep setting caps) and resets the clocks.
4. **Don't cap last.** Job 4 runs between jobs 3 and 5. Before every later job, the runner checks
   performance level `auto` and the default OD_SCLK maximum in sysfs, restores if needed, and stops
   with a loud error if it cannot.
5. **Last step of the reservation.** The runner's own `EXIT` trap restores and verifies every GPU it
   holds, before `gpu-lock` releases the node. Log the final state in `cap_guard.log` and the summary.

If a restore ever fails, stop and tell the node's admins before releasing the reservation. These
steps can't help if the whole reservation is hard-killed at once, for example a cgroup kill or a
node crash. Ask whether `gpu-lock` resets the clocks between reservations.

```bash
#!/bin/bash
# cap_guard.sh BDF -- COMMAND...: run one capped job, then restore and verify the GPU's default clocks
# before returning, however COMMAND ends. Run it inside the gpu-lock reservation, e.g.
#   gpu-lock -g 0 bash cap_guard.sh 0001:01:00.0 -- $PY session.py --exp strip --kernels gemm_pb_bf16 --out ...
set -u
BDF=$1; shift; [ "${1:-}" = "--" ] && shift
SYS=/sys/bus/pci/devices/$BDF
LOG=${CAP_GUARD_LOG:-results/blog_bf16/nonboost/cap_guard.log}
DONE=$(mktemp -u /tmp/cap_guard_done.XXXXXX)
od_max() { sed -n '/OD_SCLK/,/^[A-Z]/p' "$SYS/pp_od_clk_voltage" | sed -n '3s/.*: *\([0-9]*\)[Mm][Hh]z.*/\1/p'; }
perf() { cat "$SYS/power_dpm_force_performance_level"; }
at_default() { [ "$(perf)" = auto ] && [ "$(od_max)" = "$DEFAULT" ]; }
restore() {
  trap '' INT TERM HUP
  for i in 1 2 3 4 5; do
    sudo -n amd-smi reset -g "$BDF" -c >> "$LOG" 2>&1
    if ! at_default; then
      sudo -n amd-smi set -g "$BDF" -L sclk max "$DEFAULT" >> "$LOG" 2>&1
      sudo -n amd-smi set -g "$BDF" -l AUTO >> "$LOG" 2>&1
    fi
    if at_default; then echo "restored $BDF $(date -u +%FT%TZ) try $i" >> "$LOG"; touch "$DONE"; return 0; fi
    sleep 3
  done
  echo "CAP NOT RESTORED on $BDF $(date -u +%FT%TZ): perf $(perf), OD_SCLK max $(od_max)" | tee -a "$LOG" >&2
  return 1
}

DEFAULT=$(od_max)
if [ -z "$DEFAULT" ] || [ "$(perf)" != auto ]; then
  echo "not capping: $BDF is not at its defaults or OD_SCLK is unreadable (perf $(perf), max '$DEFAULT')" | tee -a "$LOG" >&2
  exit 1
fi
if ! sudo -n amd-smi version > /dev/null 2>&1; then
  echo "not capping: no passwordless sudo for amd-smi" | tee -a "$LOG" >&2
  exit 1
fi
echo "start $BDF $(date -u +%FT%TZ): perf auto, OD_SCLK max $DEFAULT; $*" >> "$LOG"
trap 'restore || exit 3' EXIT
# In the background so a signal interrupts `wait` at once; timeout passes it on to the job.
timeout --signal=INT --kill-after=60 "${CAP_GUARD_TIMEOUT:-40m}" "$@" &
JOB=$!
# timeout leads its own process group, which a kill of ours does not reach: the watchdog ends the job
# (it would keep setting caps) and then resets the clocks if the guard dies without restoring.
setsid bash -c "while kill -0 $$ 2>/dev/null; do sleep 1; done
  [ -e $DONE ] && exit 0
  kill -KILL -- -$JOB 2>/dev/null; sleep 1
  sudo -n amd-smi reset -g $BDF -c >> $LOG 2>&1
  echo \"watchdog reset $BDF \$(date -u +%FT%TZ)\" >> $LOG" < /dev/null > /dev/null 2>&1 &
stop() { kill -INT "$JOB" 2>/dev/null; wait "$JOB"; exit "$1"; }
trap 'stop 129' HUP; trap 'stop 130' INT; trap 'stop 143' TERM
wait "$JOB"
exit $?
```

Test it before the real run with a short command that sets a cap, for example
`bash cap_guard.sh $BDF -- sudo -n amd-smi set -g $BDF -L sclk max 1600`, and again while sending
the guard SIGTERM during a `sleep 30` after the cap. Both times the log must end with `restored`, and
sysfs must show `auto` and the default maximum.

### Job 0. Preflight

`check_kernels.py --power --ring --kernels gemm_pb_bf16,gemm_lp_bf16`. For each shape:

- **Power:** firmware power-limit residency over a 120 s solo run, excluding the first 2 s. Stop
  and report if the large kernel does not reach the limit or the small one does.
- **Ring:** after 20 s of warm-up, alternate 8 and 16 sets for four pairs of 10 s blocks. Investigate
  a timing change of 0.5% or more against the block scatter before continuing.

### Jobs 1 to 7, one GPU in this order

1. **Profilers.** `session.py --exp profilers --kernels gemm_pb_bf16 --modes none,trace,pmc,pmc_range,att_range`.
   The default omits ATT, so list the modes. All five modes on the same BDF; one cooled process per
   mode, 60 s each, scoring the last 30 s. Check the v8 kernel name and the `[1-3]` dispatch filter.
   Report the three traced launches separately from the late window, and compare both the profiler's
   kernel duration and the replay time per dispatch (with gaps) against the unprofiled event time.
2. **Input data.** `session.py --exp data --kernels gemm_pb_bf16`. The original fill sweep on the same
   allocations, especially zeros against random normal. Warm up 180 s, then three rounds of 20 s blocks,
   skipping the first 5 s of each.
3. **Neighbors and flush.** `session.py --exp neighbours --kernels gemm_lp_bf16,gemm_pb_bf16`, every
   condition traced, including solo. Small after large, and large after `read64_wg128`, each against its
   own rotating solo run. Keep the small target after the 384 MiB **read** flush, and add a one-set solo
   control (the historical flush test also switched to one set) before attributing the change to heat.
   Use the target's trace duration, not the pair time. Warm up 60 s per target, then three rounds of
   20 s blocks, skipping 5 s.
4. **Fabric clock under a cap.** `gpu-lock -g 0 bash cap_guard.sh $MRES_GPU_BDF -- $PY session.py --exp strip
   --kernels gemm_pb_bf16 --out ...` (`--exp strip`, not `--exp clock`):
   the `full`, `noload` and `noload_pro` variants (prologue loads kept in `noload_pro`) at each cap,
   the cap switched per block. Warm up 180 s, then two rounds of 20 s blocks, skipping 5 s. Before the
   run, check in the generated code that the BF16 variants delete only the intended loads. The draft
   compares the full kernel with no added cap against `noload_pro` capped to about the same compute
   clock; for FP16 that was 1,600 MHz. The BF16 full kernel runs at about 1,309 MHz at the power limit,
   so report the cap whose `noload_pro` GFXCLK is closest to the full kernel's. For that pair, give
   achieved GFXCLK, FCLK, UCLK, socket power and power-limit residency. Confirm that `cap_guard.log`
   ends with `restored` and that sysfs shows performance level `auto` and the default OD_SCLK maximum
   before job 5 starts.
5. **Repeatability and allocations.** `alloc_nested.py --kernels gemm_pb_bf16,gemm_lp_bf16`: three
   processes per shape, four independent rings at each of 8, 16, 32 and 64 sets. Preheat 120 s, then
   three rounds of 5 s blocks, skipping 0.5 s. Adapt `alloc_results.py` (paths, kernel order, labels)
   and report same-ring block variation and between-ring variation separately, with intervals.
   A fitted zero is not proof that allocation has no effect.
6. **Known work reduction.** `direction.py`: its seven M,N pairs, K = 8192 against 7936, three repeats
   in alternating order (42 runs, 21 pairs). Report the win count, the range of individual pairs and the
   range of shape means separately.
7. **Window accuracy.** `compare_run.py --episodes`, restricted in code to the `fixed` rule and these
   five v8 shapes from `EP_SHAPES`: 1024×8192×8192, 4096×4096×1024, 4096×4096×8192, 4096×14336×4096 and
   8192×8192×8192. Confirm each shape's BF16 power classification. Three fresh cooled processes per
   shape, each with one cold and three back-to-back hot recordings (15 episodes, 60 recordings). Score
   both 10 s + 2 s and 20 s + 5 s from each recording. Per window, `abs(100 × (cold / mean(hot) − 1))`,
   averaged over episodes per shape, then the median across shapes as `episodes_results.py` does.
   The Figure 6–7 traces use a different reference and cannot replace this test.

### Job 8. Four GPUs at once

Adapt `parts_mi450.sh` (`session.py --exp parts`) to the four BDFs. Run the large GEMM on all four
together, then the small GEMM on all four; drop `read64_wg128` and the FP16 kernels. Keep four
independently allocated rings per card. Warm up 180 s, then three rounds of 20 s blocks, skipping
3 s. If only one card is free, skip this job.

## Deliverables

Return `results/blog_bf16/nonboost/<attempt>/` with, per job: the raw replay spans, 1 ms firmware
samples, applicable profiler CSVs, per-run JSON, exact commands, code revisions and a summary keyed by
shape, dtype, device and condition. Include actual graph sizes, rotation, waits, clocks, power,
temperatures and outliers. Report exceptions; don't trim them. Add a top-level `summary.md` that gives,
for each row of the table at the top, the BF16 value next to the FP16 value the draft quotes now.
