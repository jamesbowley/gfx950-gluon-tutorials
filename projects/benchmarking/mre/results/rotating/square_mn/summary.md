Cold from (>= 0.95): every larger N has HBM/D >= 0.95. Plateau: every larger N within 0.5% of the HBM/D at the most sets (time: within 0.3%).

| kernel | M | N | K | load | store | D (MiB) | cold from sets (>= 0.95) | plateau HBM/D | HBM/D at plateau from | time at plateau from | repeated-order | any-order | 2L | HBM/D 1 set | time 1 set / most |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| square | 2048 | 2048 | 15360 | default | default | 128 | 3 | 1.0 | 4 | 8 | 3 | 3 | 4 | 0.055 | 0.8726 |
| square | 2048 | 2048 | 31744 | default | default | 256 | 2 | 1.0 | 2 | 2 | 2 | 2 | 2 | 0.285 | 0.9069 |
| square | 2048 | 2048 | 64512 | default | default | 512 | 1 | 1.001 | 1 | 1 | 1 | 2 | 1 | 1.0 | 1.001 |
| square | 4096 | 4096 | 6144 | default | default | 128 | 3 | 1.0 | 3 | 3 | 3 | 3 | 4 | 0.218 | 1.0199 |
| square | 4096 | 4096 | 14336 | default | default | 256 | 2 | 1.0 | 2 | 8 | 2 | 2 | 2 | 0.114 | 1.0204 |
| square | 4096 | 4096 | 30720 | default | default | 512 | 1 | 1.001 | 1 | 5 | 1 | 2 | 1 | 1.001 | 1.004 |
| square | 8192 | 8192 | 4096 | default | default | 256 | 2 | 1.014 | 8 | 8 | 2 | 2 | 2 | 0.41 | 0.9741 |
| square | 8192 | 8192 | 12288 | default | default | 512 | 1 | 1.601 | 8 | 2 | 1 | 2 | 1 | 1.201 | 0.9901 |
| square | 8192 | 8192 | 20480 | default | default | 768 | 1 | 2.259 | 1 | 1 | 1 | 2 | 1 | 2.26 | 0.9994 |
