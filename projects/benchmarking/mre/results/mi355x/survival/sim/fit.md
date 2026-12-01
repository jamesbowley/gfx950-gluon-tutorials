Replacement policies fitted to the measured survival curves (read filler, all R, N and read counts, and the primed points): RMS and worst error of the miss fraction over all measured points, where a point inside the band between a cold-start and a hot-start simulation counts as no error. Best configuration of each policy, then the 10 best overall.

| policy (best configuration) | RMS error | worst error |
|---|---|---|
| srrip_hp A=8 hash 2-bit, insert at max-2 | 0.153 | 0.556 |
| srrip_fp A=4 linear 2-bit, insert at max-2 | 0.194 | 0.536 |
| lru A=4 linear | 0.230 | 1.000 |
| plru A=4 linear | 0.230 | 1.000 |
| random A=4 linear | 0.324 | 0.659 |
| drrip A=8 hash 2-bit, insert at max-3 eps=1/64 | 0.399 | 0.770 |
| dip A=16 hash eps=1/64 | 0.483 | 0.925 |
| brrip A=4 hash 2-bit, insert at max-3 eps=1/16 | 0.515 | 0.891 |
| bip A=4 hash eps=1/64 | 0.600 | 0.994 |

| rank | configuration | RMS error | worst error |
|---|---|---|---|
| 1 | srrip_hp A=8 hash 2-bit, insert at max-2 | 0.153 | 0.556 |
| 2 | srrip_hp A=16 hash 2-bit, insert at max-2 | 0.156 | 0.571 |
| 3 | srrip_hp A=8 linear 2-bit, insert at max-2 | 0.167 | 0.761 |
| 4 | srrip_hp A=4 hash 2-bit, insert at max-2 | 0.189 | 0.650 |
| 5 | srrip_hp A=32 hash 2-bit, insert at max-2 | 0.190 | 0.735 |
| 6 | srrip_hp A=8 hash 2-bit, insert at max-3 | 0.192 | 0.716 |
| 7 | srrip_hp A=8 linear 2-bit, insert at max-3 | 0.193 | 0.753 |
| 8 | srrip_fp A=4 linear 2-bit, insert at max-2 | 0.194 | 0.536 |
| 9 | srrip_hp A=4 linear 2-bit, insert at max-2 | 0.202 | 0.971 |
| 10 | srrip_fp A=8 linear 2-bit, insert at max-2 | 0.205 | 0.648 |
