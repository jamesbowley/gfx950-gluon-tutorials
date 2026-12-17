# Thread trace and the compute clock (MI355X)

Per run: the mean over traced dispatches. Clock: shader-clock cycles over the 100 MHz reference clock between the trace's endpoints (the slowest of the traced shader engines). Cycles: the decoder's per-instruction latency (stall + issue) and idle, summed per class, per traced wave.

| run | variant | mode | SE mask | dispatches (decoded) | clock MHz slowest / mean XCD | traced us | idle before us | untraced neighbours us |
|---|---|---|---|---|---|---|---|---|
| full_allse | full | dispatch | 0xffffffff | 4 (4) | 1650 / 1830 | 196.1 | 13274.4 | 193.5 |
| full_region | full | region | 0x1 | 4 (4) | 700 / 1530 | 194.6 | 0.0 | 191.3 |
| full_steady | full | dispatch | 0x1 | 4 (4) | 1746 / 1746 | 192.9 | 999.8 | 191.8 |
| full_steady_sclk1800 | full | dispatch | 0x1 | 4 (4) | 1483 / 1483 | 218.4 | 994.2 | 218.3 |
| full_steady_sclk2080 | full | dispatch | 0x1 | 4 (4) | 1735 / 1735 | 192.8 | 1247.2 | 191.3 |
| loop_no_global_steady | loop_no_global | dispatch | 0x1 | 4 (4) | 1915 / 1915 | 170.6 | 1147.8 | 170.6 |
| loop_no_global_steady_sclk1800 | loop_no_global | dispatch | 0x1 | 4 (4) | 1581 / 1581 | 200.3 | 1121.5 | 200.1 |
| loop_no_global_steady_sclk2080 | loop_no_global | dispatch | 0x1 | 4 (4) | 1737 / 1737 | 185.0 | 1033.9 | 183.6 |
| no_lds_steady | no_lds | dispatch | 0x1 | 4 (4) | 2236 / 2236 | 153.8 | 1051.7 | 152.9 |
| no_lds_steady_sclk1800 | no_lds | dispatch | 0x1 | 4 (4) | 1708 / 1708 | 181.4 | 996.2 | 184.5 |
| no_lds_steady_sclk2080 | no_lds | dispatch | 0x1 | 4 (4) | 1873 / 1873 | 165.3 | 1008.9 | 165.1 |

Cycles per traced wave (decoder latency = stall + issue; idle counted separately):

| run | wave cycles | MFMA latency | vmcnt wait latency | lgkmcnt wait latency | barrier latency | everything else |
|---|---|---|---|---|---|---|
| full_allse | 298278 | 170927 | 2227 | 4690 | 8331 | 112103 |
| full_region | 292054 | 170916 | 2228 | 4690 | 7612 | 106608 |
| full_steady | 295762 | 170872 | 2227 | 4693 | 7975 | 109995 |
| full_steady_sclk1800 | 291745 | 170877 | 2227 | 4692 | 7368 | 106580 |
| full_steady_sclk2080 | 300663 | 170911 | 2227 | 4691 | 9051 | 113783 |
| loop_no_global_steady | 290380 | 187028 | 2228 | 4691 | 6028 | 90405 |
| loop_no_global_steady_sclk1800 | 288292 | 187020 | 2228 | 4693 | 6043 | 88307 |
| loop_no_global_steady_sclk2080 | 288979 | 187017 | 2227 | 4694 | 6078 | 88963 |
| no_lds_steady | 328008 | 199617 | 2044 | 4689 | 16541 | 105118 |
| no_lds_steady_sclk1800 | 294382 | 199516 | 2044 | 4690 | 9443 | 78690 |
| no_lds_steady_sclk2080 | 293095 | 199578 | 2044 | 4692 | 7511 | 79270 |
