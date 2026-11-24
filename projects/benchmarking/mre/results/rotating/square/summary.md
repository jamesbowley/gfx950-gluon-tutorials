Cold from (>= 0.95): every larger N has HBM/D >= 0.95. Plateau: every larger N within 0.5% of the HBM/D at the most sets (time: within 0.3%).

| kernel | M | N | K | load | store | D (MiB) | cold from sets (>= 0.95) | plateau HBM/D | HBM/D at plateau from | time at plateau from | repeated-order | any-order | 2L | HBM/D 1 set | time 1 set / most |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| square | 4096 | 4096 | 1024 | default | default | 48 | 8 | 1.003 | 8 | 8 | 6 | 7 | 11 | 0.424 | 0.9618 |
| square | 4096 | 4096 | 4096 | default | default | 96 | 4 | 1.003 | 4 | 4 | 3 | 4 | 6 | 0.284 | 1.0091 |
| square | 4096 | 4096 | 8192 | default | default | 160 | 2 | 1.003 | 3 | 2 | 2 | 3 | 4 | 0.179 | 1.0208 |
| square | 4096 | 4096 | 12288 | default | default | 224 | 2 | 1.0 | 2 | 2 | 2 | 3 | 3 | 0.129 | 1.0041 |
| square | 4096 | 4096 | 16384 | default | default | 288 | 1 | 1.0 | 2 | 6 | 1 | 2 | 2 | 0.955 | 0.9837 |
| square | 4096 | 4096 | 32768 | default | default | 544 | 1 | 1.0 | 1 | 1 | 1 | 2 | 1 | 1.0 | 0.9996 |
