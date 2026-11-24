Cold from (>= 0.95): every larger N has HBM/D >= 0.95. Plateau: every larger N within 0.5% of the HBM/D at the most sets (time: within 0.3%).

| kernel | M | N | K | load | store | D (MiB) | cold from sets (>= 0.95) | plateau HBM/D | HBM/D at plateau from | time at plateau from | repeated-order | any-order | 2L | HBM/D 1 set | time 1 set / most |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| skinny | 64 | 65536 | 256 | default | default | 40 | 8 | 0.958 | 8 | 8 | 7 | 8 | 13 | 0.117 | 0.6727 |
| skinny | 64 | 65536 | 512 | default | default | 72.1 | 5 | 1.0 | 6 | 6 | 4 | 5 | 8 | 0.073 | 0.7432 |
| skinny | 64 | 65536 | 1024 | default | default | 136.1 | 3 | 1.0 | 3 | 3 | 2 | 3 | 4 | 0.043 | 0.7663 |
| skinny | 64 | 65536 | 1536 | default | default | 200.2 | 2 | 1.0 | 2 | 4 | 2 | 3 | 3 | 0.03 | 0.7103 |
| skinny | 64 | 65536 | 2048 | default | default | 264.2 | 2 | 1.0 | 2 | 2 | 1 | 2 | 2 | 0.181 | 0.6623 |
| skinny | 64 | 65536 | 3072 | default | default | 392.4 | 1 | 1.0 | 1 | 5 | 1 | 2 | 2 | 0.999 | 1.0031 |
| skinny | 64 | 65536 | 4096 | default | default | 520.5 | 1 | 1.0 | 1 | 1 | 1 | 2 | 1 | 1.0 | 0.9992 |
| skinny | 64 | 65536 | 8192 | default | default | 1033 | 1 | 1.0 | 1 | 5 | 1 | 2 | 1 | 1.0 | 0.994 |
