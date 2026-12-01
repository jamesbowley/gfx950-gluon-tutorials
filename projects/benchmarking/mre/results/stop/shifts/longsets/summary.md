# Level shifts

Directories: longsets. 4 runs of at least 180 s. Node logs: node10.log, node11.log, node12.log, node13.log, node14.log, node8.log, node9.log.

A shift: a local peak of the difference between the 60 s means after and before a second, at least 0.2% and 4 SE (positive: slower after). Sharpness: the 20 s difference / the 60 s one (step about 1, ramp about 1/3). Channels: the 30 s after minus 30 s before change, in robust SDs of that channel's 30 s change over the run; listed if at least 3.

| run | bus | t s | size % | z | sharpness | duration s | channels that moved (change, z) | node |
|---|---|---|---|---|---|---|---|---|
| longsets/read64_s0_b65_p0 | 65 | 221 | -0.30 | 5.0 | 1.19 step | 93 | none | nothing |
| longsets/read64_s0_b65_p0 | 65 | 314 | +0.24 | 4.1 | 0.91 step | 62 | raw_SocclkFrequency[1] +14.4 (+3.1) | nothing |
| longsets/read64_s0_b65_p0 | 65 | 376 | -0.27 | 4.5 | 1.55 step | 61 | raw_SocclkFrequency[0] -4.21e+03 (-9.3), raw_SocclkFrequency max -4.21e+03 (-9.3), raw_DramBandwidthUtilization +354 (+3.6), dram_gbps +28.4 (+3.6), hbm_w +0.663 (+3.6), raw_SocclkFrequency[1] +15.1 (+3.2) | nothing |
| longsets/read64_s0_b65_p0 | 65 | 437 | +0.27 | 4.4 | 0.55 step | 697 | none | nothing |
| longsets/read64_s0_b65_p0 | 65 | 1134 | -0.50 | 8.3 | 1.13 step | 61 | raw_DramBandwidthUtilization +417 (+4.2), dram_gbps +33.5 (+4.2), raw_PcieBandwidth[0] +9.45e+03 (+4.1), raw_PcieBandwidth max +9.45e+03 (+4.1), hbm_w +0.733 (+3.9), aid_w +0.806 (+3.8) | nothing |
| longsets/read64_s0_b65_p0 | 65 | 1195 | +0.28 | 4.7 | 0.75 step | 91 | raw_MaxVrTemperature +223 (+4.4), raw_SocclkFrequency[1] -16.1 (-3.5), aid_c[0] +0.336 (+3.2), aid_c[3] +0.275 (+3.1), aid_c min +0.275 (+3.1) | nothing |
| longsets/read64_s0_b65_p0 | 65 | 1286 | +0.31 | 5.2 | 0.89 step | 74 | none | nothing |
| longsets/read64_s0_b65_p0 | 65 | 1360 | -0.50 | 8.3 | 0.89 step | 206 | xcd_c[0] +0.487 (+6.1), xcd_c max +0.487 (+6.1), xcd_c min +0.466 (+4.8), xcd_c[1] +0.466 (+4.8), raw_MaxVrTemperature +199 (+3.9), socket_w +4.47 (+3.9) | nothing |
| longsets/read64_s0_b65_p0 | 65 | 1566 | +0.43 | 7.1 | 1.33 step | 234 (end) | xcd_c min -0.489 (-5.3), xcd_c[1] -0.489 (-5.3), xcd_c[0] -0.337 (-4.6), xcd_c max -0.337 (-4.6), raw_MaxVrTemperature -199 (-4.5), aid_w -0.835 (-3.7) | nothing |
| longsets/read64_s100_b05_p0 | 05 | 79 | +0.26 | 4.8 | 1.52 step | 247 | raw_MaxVrTemperature +633 (+12.1), hbm_c max +0.522 (+11.9), hbm_c[0] +0.522 (+11.9), hbm_c[1] +0.521 (+11.8), aid_c[1] +0.297 (+4.4), hbm_c min +0.365 (+4.1) | nothing |
| longsets/read64_s100_b05_p0 | 05 | 326 | -0.49 | 8.9 | 0.91 step | 62 | hbm_c max +0.21 (+4.7), hbm_c[1] +0.209 (+4.7), hbm_c[0] +0.21 (+4.7), raw_PcieBandwidthAcc[0] +5.22e+10 (+4.0), raw_PcieBandwidthAcc max +5.22e+10 (+4.0), aid_w +0.627 (+3.9) | nothing |
| longsets/read64_s100_b05_p0 | 05 | 388 | +0.33 | 6.1 | 0.77 step | 109 | hbm_c max -0.242 (-5.7), hbm_c[0] -0.242 (-5.6), hbm_c[1] -0.241 (-5.6), raw_PcieBandwidthAcc[0] +5.22e+10 (+3.6), raw_PcieBandwidthAcc max +5.22e+10 (+3.6) | nothing |
| longsets/read64_s100_b05_p0 | 05 | 497 | +0.30 | 5.6 | -0.39 ramp | 96 | ppt0_limit_mhz +0.00133 (+7.9), raw_SocclkFrequency[1] +19.6 (+3.2) | nothing |
| longsets/read64_s100_b05_p0 | 05 | 593 | -0.26 | 4.8 | 0.57 step | 70 | none | nothing |
| longsets/read64_s100_b05_p0 | 05 | 663 | +0.39 | 7.1 | 0.25 ramp | 108 | DRAM MB per dispatch -0.000498 (-4.0) | nothing |
| longsets/read64_s100_b05_p0 | 05 | 771 | -0.25 | 4.6 | 0.09 ramp | 68 | raw_SocclkFrequency[0] +6.95e+03 (+15.3), raw_SocclkFrequency max +6.95e+03 (+15.3), ppt0_limit_mhz -0.00122 (-7.2) | nothing |
| longsets/read64_s100_b05_p0 | 05 | 839 | +0.23 | 4.1 | 0.77 step | 116 | none | nothing |
| longsets/read64_s100_b05_p0 | 05 | 955 | -0.28 | 5.2 | 1.23 step | 77 | none | nothing |
| longsets/read64_s100_b05_p0 | 05 | 1032 | +0.25 | 4.7 | 1.10 step | 663 | raw_SocclkFrequency[1] +20.4 (+3.3) | nothing |
| longsets/read64_s100_b05_p0 | 05 | 1695 | -0.30 | 5.4 | 0.77 step | 105 (end) | hbm_c max +0.244 (+5.5), hbm_c[1] +0.243 (+5.5), hbm_c[0] +0.243 (+5.5) | nothing |
| longsets/skinny64_nt_s0_be5_p0 | e5 | 950 | -0.29 | 9.3 | 0.98 step | 320 | dram_gbps +16.7 (+4.3), raw_DramBandwidthUtilization +209 (+4.3), HBM mJ per dispatch -0.0745 (-3.9), hbm_w +0.394 (+3.8), aid_w +0.36 (+3.6), socket mJ per dispatch -0.39 (-3.4) | nothing |
| longsets/skinny64_nt_s0_be5_p0 | e5 | 1270 | -0.40 | 13.0 | 0.85 step | 253 | aid_w +0.593 (+5.8), dram_gbps +21.9 (+5.7), raw_DramBandwidthUtilization +272 (+5.6), hbm_w +0.566 (+5.5), socket mJ per dispatch -0.632 (-5.4), HBM mJ per dispatch -0.0895 (-4.7) | nothing |
| longsets/skinny64_nt_s0_be5_p0 | e5 | 1523 | +0.36 | 11.9 | 0.10 ramp | 187 | dram_gbps -10.9 (-3.1), raw_DramBandwidthUtilization -135 (-3.0) | nothing |
| longsets/skinny64_nt_s0_be5_p0 | e5 | 1710 | -0.27 | 8.9 | 0.64 step | 90 (end) | hbm_c max +0.287 (+5.0), hbm_c[0] +0.284 (+4.9), hbm_c[1] +0.285 (+4.9), hbm_c[2] +0.325 (+4.5), hbm_c min +0.326 (+4.5), hbm_c[3] +0.325 (+4.5) | nothing |
| longsets/skinny64_nt_s63_bf5_p0 | f5 | 251 | +0.27 | 28.1 | 0.98 step | 760 | raw_DramBandwidthUtilization -200 (-17.9), dram_gbps -15.9 (-17.6), hbm_w -0.386 (-6.3), HBM mJ per dispatch +0.0686 (+6.2), aid_w -0.347 (-5.6), socket_w -2.08 (-4.3) | nothing |
| longsets/skinny64_nt_s63_bf5_p0 | f5 | 1011 | -0.37 | 39.0 | 0.98 step | 789 (end) | raw_DramBandwidthUtilization +279 (+25.0), dram_gbps +22.3 (+24.7), hbm_w +0.534 (+9.2), HBM mJ per dispatch -0.0973 (-8.6), aid_w +0.499 (+8.1), socket mJ per dispatch -0.519 (-5.8) | nothing |

## Runs without a shift

none

## How often each channel moved with a step

Over the shifts of kind step: how many had |z| >= 3 in that channel, and the median z (signed by the direction of the time shift, so a channel that always rises when time rises has a positive median).

| channel | steps with abs z >= 3 | median signed z |
|---|---|---|
| aid_w | 10 / 22 | -2.6 |
| dram_gbps | 10 / 22 | -2.8 |
| hbm_w | 10 / 22 | -2.7 |
| raw_DramBandwidthUtilization | 10 / 22 | -2.8 |
| HBM mJ per dispatch | 7 / 22 | +2.5 |
| hbm_c max | 6 / 22 | -0.4 |
| hbm_c[0] | 6 / 22 | -0.4 |
| hbm_c[1] | 6 / 22 | -0.4 |
| raw_SocclkFrequency[1] | 5 / 22 | +0.2 |
| socket_power_smoothed_w | 5 / 22 | -1.8 |
| socket_w | 5 / 22 | -1.8 |
| raw_MaxVrTemperature | 4 / 22 | -0.1 |
| socket mJ per dispatch | 4 / 22 | +1.5 |
| xcd_w | 3 / 22 | -1.6 |
| XCD mJ per dispatch | 2 / 22 | +1.6 |
| aid_c min | 2 / 22 | -0.0 |
| aid_c[3] | 2 / 22 | -0.1 |
| clk_mhz max | 2 / 22 | +0.5 |
| clk_mhz[6] | 2 / 22 | +0.8 |
| hbm_c min | 2 / 22 | -0.3 |
| hbm_c[2] | 2 / 22 | -0.3 |
| hbm_c[3] | 2 / 22 | -0.3 |
| hbm_max_c | 2 / 22 | -0.6 |
| ppt0_limit_mhz | 2 / 22 | +0.0 |
| raw_PcieBandwidth max | 2 / 22 | -2.3 |
| raw_PcieBandwidthAcc max | 2 / 22 | -0.2 |
| raw_PcieBandwidthAcc[0] | 2 / 22 | -0.2 |
| raw_PcieBandwidth[0] | 2 / 22 | -2.3 |
| xcd_c max | 2 / 22 | -0.2 |
| xcd_c min | 2 / 22 | -0.0 |
| xcd_c[0] | 2 / 22 | -0.2 |
| xcd_c[1] | 2 / 22 | -0.0 |
| aid_c[0] | 1 / 22 | -0.2 |
| aid_c[1] | 1 / 22 | +0.3 |
| aid_c[2] | 1 / 22 | -0.2 |
| clk_mhz min | 1 / 22 | +0.8 |
| clk_mhz[0] | 1 / 22 | +0.4 |
| clk_mhz[2] | 1 / 22 | +0.6 |
| clk_mhz[3] | 1 / 22 | +0.8 |
| clk_mhz[5] | 1 / 22 | +0.7 |
| raw_SocclkFrequency max | 1 / 22 | -0.2 |
| raw_SocclkFrequency[0] | 1 / 22 | -0.2 |
| DRAM MB per dispatch | 0 / 22 | -0.2 |
| aid_c max | 0 / 22 | +0.1 |
| busy_min | 0 / 22 | -0.2 |
| clk_mhz[1] | 0 / 22 | +0.9 |
| clk_mhz[4] | 0 / 22 | +0.7 |
| clk_mhz[7] | 0 / 22 | +0.8 |
| ppt_frac | 0 / 22 | +0.0 |
| raw_GfxBusy max | 0 / 22 | +0.0 |
| raw_GfxBusy min | 0 / 22 | -0.0 |
| raw_GfxBusy[0] | 0 / 22 | -0.0 |
| raw_GfxBusy[1] | 0 / 22 | -0.0 |
| raw_GfxBusy[2] | 0 / 22 | -0.0 |
| raw_GfxBusy[3] | 0 / 22 | +0.0 |
| raw_GfxBusy[4] | 0 / 22 | -0.0 |
| raw_GfxBusy[5] | 0 / 22 | -0.0 |
| raw_GfxBusy[6] | 0 / 22 | -0.0 |
| raw_GfxBusy[7] | 0 / 22 | -0.0 |
| raw_LclkFrequency max | 0 / 22 | -0.0 |
| raw_LclkFrequency min | 0 / 22 | +0.2 |
| raw_LclkFrequency[0] | 0 / 22 | -0.0 |
| raw_LclkFrequency[1] | 0 / 22 | +0.2 |
| raw_LclkFrequency[2] | 0 / 22 | +0.1 |
| raw_LclkFrequency[3] | 0 / 22 | +0.2 |
| raw_SocclkFrequency min | 0 / 22 | +0.1 |
| raw_SocclkFrequency[2] | 0 / 22 | -0.2 |
| raw_SocclkFrequency[3] | 0 / 22 | -0.3 |
| raw_SocketGfxBusy | 0 / 22 | +0.0 |
| raw_SocketGfxBusyAcc | 0 / 22 | -0.0 |
| socket_c | 0 / 22 | +0.0 |
