# Tiles near a partial last wave (MI355X)

Same random-normal BF16 data for every tile (same seed), each with its own rotating ring.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## nemotronh8b_up_m1024

Nemotron-H-8B up projection: M 1024 x N 21504 x K 4096, BF16, AITER a16w16.

Run `nemotronh8b_up_m1024` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 90 s (6 rounds, PPT 0.70), then 4 measured rounds of 5 s blocks.

| tile | rounds | us per dispatch | vs 256x256 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256 | 4 | 162.461 | baseline | baseline | 2100 | 2010 | 1500 | 2000 | 1310 | 747 | 138 | 0.42 | 61.3 | 1407 |
| 256x128 | 4 | 164.264 | +1.11 (0.14) | -3.12 (0.19) | 2012 | 1966 | 1500 | 2000 | 1395 | 786 | 138 | 0.93 | 63.1 | 1392 |
| 128x256 | 4 | 167.224 | +2.93 (0.10) | -2.15 (0.30) | 1997 | 1929 | 1500 | 2000 | 1381 | 770 | 136 | 0.78 | 62.2 | 1367 |

![nemotronh8b_up_m1024](fig_nemotronh8b_up_m1024_nemotronh8b_up_m1024.png)

Run `nemotronh8b_up_m1024_sclk1800` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 45 s (3 rounds, PPT 0.02), then 4 measured rounds of 5 s blocks.

| tile | rounds | us per dispatch | vs 256x256 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256 | 4 | 178.234 | baseline | baseline | 1780 | 1754 | 1500 | 2000 | 1131 | 609 | 130 | 0.05 | 54.5 | 1283 |
| 256x128 | 4 | 178.437 | +0.11 (0.46) | -4.84 (0.47) | 1692 | 1648 | 1500 | 2000 | 1158 | 614 | 133 | 0.02 | 54.4 | 1281 |
| 128x256 | 4 | 184.966 | +3.78 (0.36) | -6.84 (0.25) | 1598 | 1554 | 1500 | 2000 | 1085 | 554 | 130 | 0.00 | 52.3 | 1236 |

![nemotronh8b_up_m1024](fig_nemotronh8b_up_m1024_nemotronh8b_up_m1024_sclk1800.png)

Run `nemotronh8b_up_m1024_sclk2080` on 0000:f5:00.0 (amd-smi 7): warm-up settled after 30 s (2 rounds, PPT 0.01), then 4 measured rounds of 5 s blocks.

| tile | rounds | us per dispatch | vs 256x256 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256 | 4 | 179.456 | baseline | baseline | 1803 | 1755 | 1500 | 2000 | 1084 | 542 | 131 | 0.00 | 52.0 | 1274 |
| 256x128 | 4 | 172.524 | -3.86 (0.08) | -5.45 (0.07) | 1773 | 1722 | 1500 | 2000 | 1193 | 636 | 136 | 0.01 | 55.7 | 1325 |
| 128x256 | 4 | 174.250 | -2.90 (0.09) | -4.27 (0.04) | 1777 | 1719 | 1500 | 2000 | 1186 | 626 | 133 | 0.01 | 55.1 | 1312 |

![nemotronh8b_up_m1024](fig_nemotronh8b_up_m1024_nemotronh8b_up_m1024_sclk2080.png)

