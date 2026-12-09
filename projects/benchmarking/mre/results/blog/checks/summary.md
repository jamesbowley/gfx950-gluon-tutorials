# The public checks behind K1 to K8 (MI355X)

  k1   the empty kernel's time with this harness: graphs of at least 4 ms with one event pair, and a plain
       loop with one event pair (the post's K1 expects the dispatch floor, about 1.55 us back to back)
  k2   rocprofv3 counters for memory traffic on the 64 MiB read: which exist on this GPU (rocprofv3 -L), and
       their value per dispatch against the bytes the kernel reads, on a cold rotating ring and on one set of
       buffers replayed (warm), one rocprofv3 pass per counter
  k4   amd-smi during a power-bound GEMM run: how long one `amd-smi metric` call takes and what it reports,
       what `amd-smi monitor` offers, and what polling amd-smi costs the run (it opens /dev/kfd, which
       pauses every GPU of the node): 5 s blocks with and without a call every POLL_S, alternating
  k6   the idle share of a traced region, from traces already recorded: the plain loops of blog_tools (trace)
       and the graph replays of blog_profiler (trace), as sum of kernel durations against the traced span

## K1: the empty kernel

- Graph replay, one event pair: 1.560 us per dispatch (2560 per replay).
- Plain loop, one event pair: 9.275 us per launch (the host's launch rate, not the GPU).

## K2: memory-traffic counters

62 memory-traffic counters in `rocprofv3 -L`; tested: FETCH_SIZE, TCC_EA0_RDREQ_DRAM_sum, TCC_EA0_RDREQ_DRAM_32B_sum, TCC_EA0_RDREQ_32B_sum, TCC_EA0_RDREQ_sum. FETCH_SIZE is in KB; the TCC_EA0_RDREQ counters count requests (the _32B ones count 32-byte units). Under --pmc every counted dispatch starts with the caches reset (HANDOVER.md), so the warm column shows what --pmc can see of a warm set.

| counter | per dispatch, cold ring | per dispatch, one set (warm) | bytes per unit | cold, bytes / bytes read | warm, bytes / bytes read |
|---|---|---|---|---|---|
| FETCH_SIZE | 6.555e+04 | 6.555e+04 | 1024 | 1.000 | 1.000 |
| TCC_EA0_RDREQ_DRAM_sum | 5.245e+05 | 5.245e+05 | 128 | 1.000 | 1.000 |
| TCC_EA0_RDREQ_DRAM_32B_sum | 2.098e+06 | 2.098e+06 | 32 | 1.000 | 1.000 |
| TCC_EA0_RDREQ_32B_sum | 0 | 0 | 32 | 0.000 | NaN |
| TCC_EA0_RDREQ_sum | 5.245e+05 | 5.245e+05 | 128 | 1.000 | 1.000 |

**Reading:** every usable counter gives exactly the bytes the kernel reads (1.00), on the cold ring and on the warm set alike. They count what leaves the L2 towards memory, not what the memory itself serves, and counter collection resets the caches before each counted dispatch. So no public rocprofv3 counter can tell a cold measurement from a warm one on this GPU, and the post's K2 has to be a timing check instead (K3: double the copies and the time does not move). The 128 bytes per request of TCC_EA0_RDREQ is inferred from the ratio, not documented here.

## K4: amd-smi

**Reading:** `amd-smi metric` reports the clock per XCD and the socket power; `amd-smi monitor -p -u -w INTERVAL` repeats it with a whole-second interval. One call costs about 0.26 s of host time and opens /dev/kfd, which pauses every GPU of the node: polling once a second hardly moves the mean but stretches single replays. Sample the clock and power at a few points of a long run, not continuously, and never from inside a short timed region.

- One `amd-smi metric --clock --power` call takes 0.26 s (exit 0).
- Polling it every 1 s during the power-bound GEMM: +0.04% on the mean replay time (26 calls, 0.26 s each); the longest replay per dispatch 585.2 us polling against 353.2 us quiet.
- Firmware sampler over the run: 1676 MHz, 1392 W.

`amd-smi metric` output (first part):

```text
{
    "gpu_data": [
        {
            "gpu": 6,
            "power": {
                "socket_power": {
                    "value": 280,
                    "unit": "W"
                },
                "gfx_voltage": "N/A",
                "soc_voltage": "N/A",
                "mem_voltage": "N/A",
                "throttle_status": "N/A",
                "power_management": "ENABLED",
                "ubb_power": "N/A"
            },
            "clock": {
                "gfx_0": {
                    "clk": {
                        "value": 2391,
                        "unit": "MHz"
                    },
                    "min_clk": {
                        "value": 500,
                        "unit": "MHz"
                    },
                    "max_clk": {
                        "value": 2400,
                        "unit": "MHz"
                    },
                    "clk_locked": "DISABLED",
                    "deep_sleep": "DISABLED"
                },
                "gfx_1": {
                    "clk": {
                        "value": 2389,
                        "unit": "MHz"
                    },
                    "min_clk": {
                        "value": 500,
                        "unit": "MHz"
                    },
                    "max_clk": {
                        "value": 2400,
                        "unit": "MHz"
                    },
                    "clk_locked": "DISABLED",
                    "deep_sleep": "DISABLED"
                },
                "gfx_2": {
                    "clk": {
                        "value": 2394,
                        "unit": "MHz"
                    },
                    "min_clk": {
                        "value": 500,
                        "unit": "MHz"
                    },
                    "max_clk": {
                        "value": 2400,
                        "unit": "MHz"
                    },
                    "clk_locked": "DISABLED",
                    "deep_sleep": "DISABLED"
                },
                "gfx_3": {
                    "clk": {
                        "value": 2393,
                        "unit": "MHz"
                    },
                    "min_clk": {
                        "value": 500,
                        "unit": "MHz"
                    },
                    "max_clk": {
                        "value": 2400,
                        "unit": "MHz"
                    },
                
```

`amd-smi monitor --help` (first part):

```text
usage: amd-smi monitor [-h] [-p] [-t] [-b] [-o] [-u] [-m] [-n] [-d] [-e] [-v] [-r] [-q]
                       [-V] [--sort-by-pid] [-w INTERVAL] [-W TIME] [-i ITERATIONS]
                       [-g GPU [GPU ...]] [--json | --csv] [--file FILE] [--overwrite]
                       [--append] [--loglevel LEVEL]

AMD System Management Interface | Version: 26.5.0+2b22ab01 | ROCm version: 7.14.0 | Platform: Linux Baremetal

Monitor a target device for the specified arguments.                                  
If no arguments are provided, all arguments will be enabled.                                  
Use the watch arguments to run continuously.

Monitor Arguments:
  -h, --help                   show this help message and exit
  -p, --power-usage            Monitor power usage and power cap in Watts
  -t, --temperature            Monitor temperature in Celsius
  -b, --base-board-temps       Monitor base board temperatures in Celsius
  -o, --gpu-board-temps        Monitor GPU board temperatures in Celsius
  -u, --gfx                    Monitor graphics utilization (%) and clock (MHz)
  -m, --mem                    Monitor memory utilization (%) and clock (MHz)
  -n, --encoder                Monitor encoder utilization (%) and clock (MHz)
  -d, --decoder                Monitor decoder utilization (%) and clock (MHz)
  -e, --ecc                    Monitor ECC single bit, ECC double bit, and PCIe replay error counts
  -v, --vram-usage             Monitor memory usage in MB
  -r, --pcie                   Monitor PCIe bandwidth in Mb/s
  -q, --process                Enable Process information table below monitor output;
                                   Process Name may require elevated permissions
  -V, --violation              Monitor power and thermal violation status (%);
                                   Only available for MI300 or newer ASICs
  --sort-by-pid                Group process output by PID instead of GPU. Only applies when --process is used.

Watch Arguments:
  -w, --watch INTERVAL         Reprint the command in a loop of INTERVAL seconds
  -W, --watch_time TIME        The total duration of TIME to watch the command
  -i, --iterations ITERATIONS  The total number of ITERATIONS to repeat the command

Device Arguments:
  -g, --gpu GPU [GPU ...]      Select a GPU ID, BDF, or UUID from the possible choices:
                               ID: 0 | BDF: 0000:05:00.0 | UUID: 410075a3-0000-1000-803d-84f80120486a
                               ID: 1 | BDF:
```

## K6: idle share of a traced region

| run | source | dispatches | idle share % | median gap us |
|---|---|---|---|---|
| gemm_pb_trace | plain loop (blog_tools trace) | 336960 | 0.5 | 0.00 |
| read1m_trace | plain loop (blog_tools trace) | 3481374 | 85.8 | 11.56 |
| read64_trace | plain loop (blog_tools trace) | 3249674 | 30.2 | 3.68 |
| skinny64_trace | plain loop (blog_tools trace) | 131022 | 0.5 | 0.00 |
| gemm_lp_trace_r0 | graph replays (blog_profiler trace) | 57856 | 0.0 | 0.00 |
| gemm_pb_trace_r0 | graph replays (blog_profiler trace) | 43232 | 0.2 | 0.00 |
| read64_trace_r0 | graph replays (blog_profiler trace) | 680768 | 0.2 | 0.00 |
| skinny64_trace_r0 | graph replays (blog_profiler trace) | 40960 | 0.0 | 0.00 |

