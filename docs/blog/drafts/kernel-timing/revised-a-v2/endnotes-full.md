# Full endnotes (not for publication)

The complete per-figure protocol from `README.md` as of December 17, 2026, before the endnotes were cut
to the test environment and a short protocol. Kept for reviewers and for `claims.md`; the published
endnotes are in `README.md`.

## Endnotes

(kt-a-endnote-a)=

[a] Test Environment, MI355X

Testing conducted by AMD from November 20 to December 9, 2026, on one node of eight MI355X GPUs.

*Kernels.* A 1 MiB and a 64 MiB read, and FP16 GEMMs of 64×65536×8192 (64×256 tile, the large-input
GEMM), 2048×2048×8192 (256×256 tile, the below-limit GEMM) and 4096×4096×8192 (256×256 tile,
power-bound). Other kernels behind single results: an empty kernel; a 16 MiB read (the first reads
after filling the copies); a 512×32768×8192 GEMM (the cache-modifier comparison); a 4096×4096×7168
GEMM and a tiled read (the allocation comparison); and a kernel that spins on one workgroup to model
near-idle gaps. The FP16 GEMMs use AITER's gfx950 Gluon kernel (commit `2273f00f72` for the November
runs, `6350d6f0ca` for the December runs), a port of the final kernel of the Gluon GEMM tutorial. Throughput is
2·M·N·K floating-point operations per GEMM, and the peak is 1,048,576 FP16 operations per clock
cycle, which is 2,517 TFLOPS at 2,400 MHz. Inputs are random normal unless stated.

*Reference.* A graph of at least 4 ms of launches, replayed back to back over separately allocated
copies of every tensor (at least 32, and enough to pass 512 MiB between two uses of a copy), after
one 512 MiB read, with an event after every replay. The rules in the text give the minimum (8
copies, a 256 MiB read, one event pair); the reference used more.

*Protocols.* "Three fresh processes" means one process per condition and three processes for each:
the warmed-up timing-method runs behind the large-input GEMM row of Table 5, the `do_bench`
flush comparisons, and the cache-modifier comparison. Other comparisons ran in one process, with the
conditions alternating in shuffled rounds of 5 s blocks, four rounds, after a warm-up that stops
when two windows agree: one set of buffers against rotating copies, input data and bursts after
gaps. The profiler comparison is one run per tool. The warm-up and starting-state results come from
separate long runs, three or more per condition. The two-window rule used 10 s windows, or 33 s for
a power-bound kernel so that each covers a whole slow clock cycle, and stopped when two agreed within
0.25%. We evaluated the fixed measurement window in nine
separate runs, three per starting state. The worst-case error adds two standard deviations to the
largest absolute bias across those states. The eight-GPU comparison ran two processes per GPU, on
all GPUs at once. Between three fresh processes, the reference's results differ by 0.02% for the
power-bound GEMM, 0.34% for the 64 MiB read and 1.3% for the 1 MiB read.

*Clocks and power* come from the GPU's 1 ms firmware metrics. Clocks are the slowest compute die's,
except where the text says the mean over the eight dies; the model run recorded only the mean.

Server manufacturers may vary configurations, which can yield different results. Performance may also
vary based on the use of the latest drivers and optimizations.

AMD system configuration:

- 8× AMD Instinct MI355X GPU, 288 GB HBM3E each, 1,400 W power cap
- CPU: 2× AMD EPYC™ 9575F 64-Core Processor
- Host OS: Ubuntu 24.04 (container), Linux kernel 5.15
- GPU driver: amdgpu 6.16.6
- Software: AMD ROCm™ software 7.14, PyTorch 2.13.0, Triton 3.9.0 (commit `bbe38e5742`), rocprofv3 1.3.2, AMD SMI 26.5.0
- The Qwen3-30B-A3B run: vLLM 0.32.1.dev0 on ROCm 10.2

(kt-a-endnote-b)=

[b] Test Environment, MI450 series

Testing conducted by AMD from December 10 to 16, 2026, on one node of four MI450 series GPUs.
Figures 7 and 8 use MI455X measurements from December 15, and the clock-cap comparison MI455X
measurements from December 16.

*Reference.* That of [a], except that the rotation uses at least 8 copies and passes 384 MiB of other
data between two uses of a copy (1 GiB for tensors read with non-temporal loads), after one 384 MiB
read.

*Clock cap.* On `0001:01:00.0`, our Gluon power-bound GEMM for gfx1250 (4096×4096×8192, BF16, FP32
accumulation) with its hot-loop loads removed ran with no added cap and under a 1,600 MHz cap. Its
mean compute clock was 1,427 and 1,238 MHz, and its fabric clock 1,599 and 1,789 MHz, respectively.

*BF16 kernels on MI455X.* On `0001:01:00.0` (power management firmware 02.125.15.121), we ran our gfx1250
Gluon power-bound GEMM (4096×4096×8192) and AITER's gfx1250 Gluon `gemm_a16w16` (`31f72a4081`), both with BF16 inputs and output.
For GLM-5 we used the default 64×32×256 tile (128 workgroups) because AITER had no tuned entry for
this shape.

*Figure 7, both GPUs.* We cooled each GPU until the socket temperature fell less than 0.3 °C over
30 s, with a 300 s cap. On MI355X we also waited for the mean compute clock to stay below 1,800 MHz
for 1 s. On MI455X we used temperature alone. The idle clocks just before launch were about 1,410 and
2,235 MHz, respectively. For each of three cooled starts we queued four-launch graphs for 2 s, longer
graphs for 300 s, then four-launch graphs for 2 s. Long graphs contained 32 and 576 launches on
MI355X (power-bound and skinny), 48 and 744 on MI455X. We compared short graphs with the final short phase
and longer graphs with their final minute. After 100 ms we grouped replays by midpoint into 40
intervals per decade, weighting by launch count.

*Figure 8, both GPUs.* The host queued long graphs for 29 s, then short graphs for 1 s as the
reference. For nonzero pauses we drained the queue and the host slept. At 0 ms the next graph was
already queued. We used the same graph size before and after each pause: four launches for the
power-bound GEMM and 64 on MI355X or 96 on MI455X for GLM-5. We assigned replays by midpoint and divided
total replay time by total launches. Panel A uses 1 ms timing windows; panel B uses a single 20 ms
window from restart. We report the mean and range of changes from each trial's reference, with six
trials per pause from 2 to 5 ms and three elsewhere. The clock traces in A show MI355X only, averaged
over the eight compute dies in 2 ms windows, then across trials.

Server manufacturers may vary configurations, which can yield different results. Performance may also
vary based on the use of the latest drivers and optimizations.

AMD system configuration:

- 4× AMD Instinct MI450 series GPUs, 432 GiB HBM4 each, 2,500 W power cap (MI455X, IFWI 113-M4500001-000B)
- CPU: AMD engineering sample (100-000001046-04)
- Host OS: Linux kernel 7.0.0
- GPU driver: amdgpu 7.1.0
- Software: ROCm 10.3.0 (October 26, 2026 build), PyTorch 2.15.0 (the ROCm 10.2 wheel), Triton 3.9.0 (commit `1910cac5e0`), rocprofv3 1.4.2, AMD SMI 27.2.0

(kt-a-endnote-c)=

[c] Test Environment, MI355X after a driver and firmware update

Testing conducted by AMD on December 10, 11, 15 and 16, 2026, on MI355X GPUs of the system in [a],
after a driver and firmware update: amdgpu 6.19.14, power management firmware 04.86.18.00, AMD SMI
26.5.0, ROCm 7.14, PyTorch 2.13.0, and Triton 3.9.0. Unless stated, the power-bound GEMM is the
4096×4096×8192 Gluon GEMM with BF16 inputs and output (AITER `6350d6f0ca`), and the GLM-5 decode GEMM is the
FlyDSL kernel of [d].

*Figure 1 and Table 5 (December 15).* Each kernel ran on one GPU: the 1 MiB read on `0000:85:00.0`,
the 64 MiB read on `0000:e5:00.0`, the GLM-5 decode GEMM on `0000:f5:00.0` and the power-bound GEMM on
`0000:95:00.0` (VBIOS build `00193069`, 1,400 W power limit, FlyDSL 0.4.1). We shuffled the method
order and ran ten fresh processes per method and kernel, each after 60 s of idle time. Each cell
reports the mean of the ten process results and their sample standard deviation as a percentage of
that mean. We called each Triton helper once with `return_mode="all"` and averaged all returned
samples, matching its default statistic. The event and trace methods timed one loop of about
100 ms after one untimed launch: 44,841, 8,514, 13,534 and 540 launches, respectively. For
`rocprofv3 --kernel-trace` we averaged the target kernel's dispatch durations in that loop. For
GLM-5 we prepared the compiled FlyDSL dispatch and arguments before timing so that the Python
wrapper did not run between launches. Our reference used events at replay boundaries, discarding
25 s and averaging the next 5 s. Each replay lasted at least 4 ms on average. We rotated 1,024 copies
of the 1 MiB input, 32 of the 64 MiB input, 64 of the GLM-5 weights and 32 of each power-bound GEMM
tensor. Tensors below 1 MiB stayed fixed.

*Figure 2 (December 16).* Each kernel ran on its Figure 1 GPU with the Figure 1 protocol and loop
sizes. The reduced versions used the same compiled kernel and grid: K = 1984 and 7936 are whole
numbers of K tiles, and the 62 MiB read keeps its workgroup count. As a control, the 1 MiB read was
timed against itself; every method's control interval contained zero. In each of ten repeats we
shuffled the methods and timed the full and reduced versions in back-to-back fresh processes,
alternating their order. We report the change in the mean of the ten process results and the
direction of each same-repeat pair.

*Figure 3 (December 15).* On `0000:85:00.0`, we traced three loops on one stream with `rocprofv3`
1.3.2 (`--sys-trace --selected-regions`). After an untimed pass, one event pair bracketed 32 eager
reads, four replays of 32 reads each on the same 1 MiB input, or three eager calls of the BF16
power-bound GEMM. Each panel shows 750 µs from the start of the first host launch call. For the
brackets in A and B, we subtracted the first kernel's start timestamp from the 32nd kernel's end
timestamp in the trace. In B this selects only the first replay.

*Clock accuracy (December 10).* The FP16 power-bound and below-limit GEMMs of [a], with every
workgroup reading the GPU's cycle and time counters (`s_memtime`, `s_memrealtime`) at its start and
after its last stores. Each condition ran for 60 s back to back after a warm-up, with the firmware
metrics every 1 ms and `amd-smi metric` every 5 s. Whether a command disturbs running work was tested
with a single-thread cache probe on the same GPU, 10 trials per command: with the older driver of [a]
(amdgpu 6.16.6), `amd-smi metric` paused running work on every busy GPU of the node; with amdgpu
6.19.14 it disturbed none of 10 trials.

*Clock experiments (Figures 5 and 6).* Both used the gfx950 Gluon kernel in our AITER checkout
(`6350d6f0ca`) on MI355X `0000:65:00.0`, VBIOS build `00193069`, with a 1,400 W power limit. We timed
graph replays with rotating buffers of random-normal inputs. Each clock setting ran in a separate
process. After warm-up we interleaved four rounds of shuffled 5 s blocks, excluding the first second
of each block. We set caps with `amd-smi set -L sclk max` and read the slowest compute die's clock
from the firmware's 1 ms samples.

*Figure 5 (December 16).* We used the BF16 384×64640×4096 shape in
[AITER's tuning table](https://github.com/ROCm/aiter/blob/9a9140a38afe74e1b54e11a67c60b527129d932f/aiter/configs/model_configs/dsv4_bf16_tuned_gemm.csv#L851),
which corresponds to the output projection (LM head) at tensor parallelism 2. The table selects
Torch. We explicitly ran two Gluon tiles, each with the original row clamp and an experimental mask
on loads of the left operand, which fills the discarded rows with zeros. Both tiles handle the last
columns identically. At 128 rows the mask compiles away. The outputs matched exactly on the first
buffer set we checked. Each replay used 256 launches over 256 input, four weight and 16 output
buffers. Panel A includes no added cap and caps of 1,500, 1,650, 1,700, 1,750, 1,800 and 2,080 MHz.
The last two did not constrain both tiles. For the smaller tile relative to the zero-padded larger
tile, the paired 95% confidence intervals across rounds were −5.15% ± 0.17 percentage points under
the 1,750 MHz cap and +1.03% ± 0.24 points with no added cap.

*Figure 6 (December 16).* We used the BF16 4096×4096×8192 GEMM with a 256×256 tile. The prologue
fills 64 of the 128 operand registers used by the loop. For the repeated BF16 pair only, we inserted
one wait and 128 bitwise AND instructions with an all-ones mask before the loop in both kernels.
These preserve the contents of the first 64 operand registers and copy them into the remaining
registers. We checked the disassembly: within each pair only the 64 hot-loop `ds_read_b128`
instructions were removed. Warm-up settled after 110 s at each setting. Each graph replay used 32
launches over 32 sets of buffers. Within each round we estimated cycles as time in µs × slowest-die
clock in MHz, then calculated the percentage change from the corresponding full kernel. The bars
show the mean change and the whiskers show paired 95% Student t confidence intervals over four
rounds.

*BF16 cold starts and pauses (Figures 7 and 8, December 15).* We ran both kernels on `0000:85:00.0`
for cold starts and on `0000:65:00.0` for pauses, with the same rotating buffers throughout each
sweep and the windows of [b]. For cold starts we timed four launches together to resolve the first
few launches, and compared three cold starts per kernel with each run's final four-launch phase. In
one power-bound GEMM run the longer graphs slowed down between the two measurement windows and recovered
before the reference phase. We kept that start in Figure 7A and used a separate repeat for the
settling curve in Figure 7B; using the repeat in A too would change the first 40 ms result from
+7.6% to +7.9%. For pauses we included all 36 trials per kernel. We timed the GLM-5 decode GEMM's pauses
with 64 launches per graph, because timing just four changed the load. The supporting recovery plot
assigns replays and 1 ms firmware samples to the same 2 ms intervals and computes socket power from
energy differences.

Server manufacturers may vary configurations, which can yield different results. Performance may also
vary based on the use of the latest drivers and optimizations.

(kt-a-endnote-d)=

[d] Test Environment, model-shaped GEMM, buffer reuse and neighbor comparisons on MI355X

Testing conducted by AMD on December 11, 14, 15 and 16, 2026, on the MI355X system and updated
software of [c], with FlyDSL 0.4.1. The GPUs used their default compute-clock policy and a 1,400 W
power limit.

*Kernel.* The `64×4096×2048` BF16 GEMM uses the gfx950 configuration from AITER's
`glm5_bf16_tuned_gemm.csv` at `6350d6f0ca`: a `32×32×64` tile, eight pipeline stages, four waves per
workgroup, and no split-K. The two tiles along M and 128 along N give 256 workgroups. The harness
calls AITER's FlyDSL launcher with preallocated contiguous tensors and seeded random-normal inputs.
We checked its output against FP32 matrix multiplication. This is a microbenchmark of a model-tuned
kernel, not an inference run.

*Launch path (December 11).* Through AITER's public FlyDSL launcher, one event pair around a plain
loop measured 57.56 µs per call, the mean of three fresh processes, with median gaps of 54 to 58 µs
between dispatches in a kernel trace. In a separate check on `0000:65:00.0`, preparing the compiled
dispatch and its arguments once reduced the loop time from 57.36 to 6.18 µs per call (median of five
loops of 4,000 calls).

*Buffer reuse (Figure 4, December 15).* All four kernels ran on the same MI355X (`0000:95:00.0`). We
compared one buffer set with 1,024 rotating copies of the 1 MiB input, 32 of the 64 MiB input, 64 of
the GLM-5 weights or 32 copies each of A, B and C for the BF16 power-bound GEMM. We used GPU events
at graph replay boundaries, without a profiler or per-call flush. Warm-up settled after 20 s for both
reads and the GLM-5 decode GEMM and 80 s for the power-bound GEMM. We shuffled the two 5 s blocks in each of
four paired rounds, excluded the first second of each block and averaged the four percentage changes
in time relative to rotation. The paired 95% confidence intervals for these changes were at most
±0.16 percentage points. For each condition, we multiplied the mean GPU-wide HBM bandwidth from the
1 ms firmware metrics (`DramBandwidthAcc`) by the mean time per launch. These estimates include all
HBM traffic during the measurement windows, reads and writes; they are not cache hit rates. To
attribute the remaining traffic (December 16), we repeated both GEMMs with only the output rotating:
the traffic per launch then matched the output's size, 32 MiB for the power-bound GEMM and 0.5 MiB
for GLM-5.

*Launch counts (Figure 9 and the equal-count comparison, December 15).* A ratio sweep (Figure 9) and
an equal-count grouping sweep (1:1 to 4:4) ran on `0000:65:00.0` in separate processes, with the
BF16 power-bound GEMM of [c]. Each kernel used the same buffer
rotation alone and in a mix, on one stream. We warmed up by replaying the shuffled schedules until
two consecutive windows agreed within 0.25%: 189 s for the ratio sweep and 72 s for the grouping
sweep. This tests the mix, not thermal equilibrium for each schedule. We then ran five shuffled
rounds of 3 s blocks, tracing 0.25 s of graph submissions in each measured block with
`rocprofv3 --kernel-trace`. Each kernel's time is the mean of its own dispatch durations, compared
with its solo mean in the same round. The share of traced time is the sum of a kernel's dispatch
durations divided by the span from the first dispatch's start to the last dispatch's end. Socket
power and the mean clock across the eight compute dies are averaged over each block after its first
second, then across rounds; they are not readings for an individual dispatch. As a control, we
replayed the identical power-bound GEMM graph on the same buffers under a second label: its mean
change was −0.09% (−0.44% to +0.16% over five rounds). Repeating both sweeps in fresh processes on
the same GPU gave a GLM-5 decode GEMM change of +19.0% at 1:1 and +1.2% at 1:26, and a control change of
−0.03%. In the grouping sweep, the read took 0.6% longer than alone at 1:1 and 12.4% at 4:4 (0.9%
and 12.3% in the repeat), and the GLM-5 decode GEMM 16.6% and 4.4% (21.2% and 4.3%).

*Below-limit pair (December 14).* On the same GPU, two fresh processes used the same single-stream
graph, buffer rotation and trace protocol, each warming up on its own schedules for 48 s before five
measured rounds. Neither process launched the power-bound GEMM. Each included both solo graphs, an
identical repeat of each, and 1:1, 2:1, 1:2 and 4:4 sequences (GLM-5 decode GEMM launches : reads). At 1:1
the GLM-5 decode GEMM took 1.03% and 0.95% longer than alone in the two processes, and the read changed by
+0.28% and −0.01%. The power limit was active about 1.3% of the time, against at least 99.9% in the
two-GEMM pairs. Across all four schedules, the GLM-5 decode GEMM took 0.86 to 1.08% longer and the read
stayed within 0.3% of its solo time.

Server manufacturers may vary configurations, which can yield different results. Performance may also
vary based on the use of the latest drivers and optimizations.

(kt-a-endnote-e)=

[e] Test Environment, supporting GEMM results on MI355X (added December 17, after the BF16 reruns)

Testing conducted by AMD on December 17, 2026, on the MI355X node of [a] (`smci355-ccs-aus-m01-29`)
with amdgpu 6.19.14, ROCm 7.14, PyTorch 2.13.0, Triton 3.9.0 and AMD SMI 26.5.0, as in [c]. A reboot on
December 16 at about 20:45 UTC had returned every GPU to power management firmware 04.86.11.02
(`0x04560b02`) and VBIOS `113-M355-01-1K1-010C`, build `00167319`; [c] used 04.86.18.00 and
`113-M355-01-1K1-040C`, build `00193069`. The runs went ahead on that firmware by decision and are
reported as their own environment. Run plan: `BF16_RUN_PLAN.md`; full tables: `BF16_RUN_RESULTS.md`.
Paths below are under `projects/benchmarking/mre/` unless they start with `mres/`.

*Kernels.* BF16 A, B and C with FP32 accumulation on AITER's gfx950 Gluon kernel (`6350d6f0ca`):
`gemm_pb_bf16` 4096×4096×8192 (256×256 tile), `gemm_lp_bf16` 2048×2048×8192 (256×256 tile, 64
workgroups) and `skinny64_bf16` 64×65536×8192 (64×256 tile); `cgflip_m512_bf16` 512×32768×8192
(256×256 tile); `mre_alloc.py --dtype bfloat16` 4096×4096×7168 (128×128 tile). Preflight
(`results/blog/preflight_bf16_dec17`, `0000:95:00.0`): each kernel's tensors were BF16, its code used
`v_mfma_f32_16x16x32_bf16`, its relative L2 error against FP32 was 1.7e-3, and run alone for 120 s
after cooling it was at the power limit 99.6%, 0.0% and 1.8% of the time (from 2 s on). AMD's MI355X
brochure lists 2.5166 PFLOPS dense for both FP16 and BF16.

*Input fills* (`results/blog/fills_bf16_dec17`, `0000:95:00.0`). One process per kernel, six fills
(randn, zeros, ones, trig, uniform, hpl), each with its own rings generated in BF16 (the large-input
GEMM with at least 8 copies per tensor), four paired rounds of 5 s blocks after warm-up. Power-bound:
zeros −13.42% (±0.19), slowest die 2,202 against 1,726 MHz (mean 2,242 against 1,799); trig −1.25%
(±0.28). Below-limit: zeros −1.91% (±0.04). Large-input: every fill within 0.13%.

*Flush* (`results/blog/dobench_bf16_dec17`, `0000:95:00.0`). One process per condition and repeat,
three repeats, Welch's t. Large-input GEMM against the reference: `do_bench` +20.96% (+19.77 to
+22.16), read flush +0.90% (+0.78 to +1.02), no flush +1.25% (+1.12 to +1.38), `do_bench_cudagraph`
−6.34%. Power-bound GEMM: `do_bench` +1.38% (+1.06 to +1.70).

*Cache modifier* (`results/blog/cgflip_bf16_dec17`, `0000:65:00.0`). Three processes per condition.
`.cg` against default loads: +2.16% (±0.15) with rotating copies, −14.36% (±5.29) under `do_bench`;
`do_bench` with default loads was 15.3% above the reference.

*Profiler* (`results/blog/profiler_bf16_dec17`, `0000:95:00.0`). One process per tool, warmed up with
the tool's region closed, then four 5 s blocks. Tool's time against no profiler: power-bound
−5.19% (`--pmc` one counter) and −4.80% (eight counters); below-limit +0.27% and +0.06%; median idle
after each kernel 42.0 to 86.0 µs across the three kernels.

*Clock check* (`results/blog/clock_accuracy_bf16_dec17`, `0000:95:00.0`, with no other GPU process on
the node). Slowest-die readings against the workgroups' own clock: alone +0.88% (1 ms firmware
average) to +1.66% (`amd-smi`); with 1 ms spin gaps up to +24.0%; with 64 MiB reads alongside up to
+19.5%. The stamps cost 0.13% (power-bound) and 0.38% (below-limit).

*Warm-up* (`results/stop/startstate_bf16_dec17`, `0000:85:00.0`; analysis
`mres/results/start_state_bf16_dec17`). Nine 300 s runs, three per start: cold (idle until the socket
temperature stopped falling, up to 300 s), hot0 (queued straight behind 180 s of the power-bound
GEMM) and hot60 (after it and 60 s of idle). 25 s + 5 s: modeled worst case 0.60%. 0.5 s + 2 s: mean
error −1.03% cold, −0.05% hot0, −0.76% hot60, worst case 1.46%. 2 s + 10 s per run: hot0 −0.04 to
+0.25%, hot60 −0.55 to −0.77%, cold −0.48 to −0.89%. Two windows of 33 s within 0.25%, from cold:
0.18 to 0.27% from settled, stopping at 69 to 76 s. The dominant period of the 1 s means after 60 s
is 34 s in time and clock in every run (the resolution of a 240 s window), peak-to-peak 0.6 to 1.0%
over 5 s means. Ceiling (`mres/results/roofline_clock_bf16_dec17`, the cold runs): 1,572 TFLOPS,
62.5% of peak at 2,400 MHz, 84.0% at the mean clock (1,784 MHz), 86.9% at the slowest die's
(1,724 MHz).

*Bursts* (`results/blog/gemmgap_bf16_dec17` on `0000:65:00.0`, `results/blog/gemmgap_gpu85_bf16_dec17`
on `0000:85:00.0`). Bursts of four power-bound GEMMs after a spin on one workgroup, each GEMM timed by
its workgroups' `s_memrealtime` stamps, 120 s warm-up, four rounds. Against back to back, on `65` and
`85`: 100 µs −4.15% and −3.79%, 1 ms −3.04% and −2.88%, 5 ms −0.85% and +0.48%, 20 ms −0.25% and
+0.66%. Below-limit GEMM after 5 and 20 ms: +1.49% and +1.47%.

*Allocation* (`results/blog/alloc_bf16_dec17`, `0000:65:00.0`). Two processes, 16 separately allocated
sets each, two traced passes: spread between sets 0.92% and 1.06%, pass-to-pass correlation 0.88 and
0.96, 95th-percentile error of an 8-copy mean 0.13%.

*Table 5, large-input row* (`results/blog/naive10_skinny64_bf16_dec17`, `0000:95:00.0`, ROCr 7). The
Figure 1 protocol of [c]: ten fresh processes per method, each after 60 s of idle, loop sized from
the FP16 twin's graph time (499 launches). Reference 200.28 µs (CV 0.06%); `do_bench` 227.85 µs
(+13.8%); `do_bench_cudagraph` 200.16 µs (−0.06%).

*Eight GPUs* (`results/blog/parts_bf16_dec17`). All eight GPUs at once, two processes per GPU of the
power-bound GEMM plus one with the reference and `do_bench` paired: between GPUs 4.17% (within a GPU
0.27%), 4.10% for the one-process reference and 4.22% with `do_bench`.

Server manufacturers may vary configurations, which can yield different results. Performance may also
vary based on the use of the latest drivers and optimizations.
