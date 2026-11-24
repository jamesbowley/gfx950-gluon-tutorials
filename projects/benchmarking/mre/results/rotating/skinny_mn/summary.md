Cold from (>= 0.95): every larger N has HBM/D >= 0.95. Plateau: every larger N within 0.5% of the HBM/D at the most sets (time: within 0.3%).

| kernel | M | N | K | load | store | D (MiB) | cold from sets (>= 0.95) | plateau HBM/D | HBM/D at plateau from | time at plateau from | repeated-order | any-order | 2L | HBM/D 1 set | time 1 set / most |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| skinny | 16 | 32768 | 2048 | default | default | 129.1 | 3 | 1.003 | 3 | 3 | 2 | 3 | 4 | 0.007 | 0.6185 |
| skinny | 16 | 32768 | 4096 | default | default | 257.1 | 2 | 1.002 | 2 | 3 | 1 | 2 | 2 | 0.035 | 0.7059 |
| skinny | 16 | 32768 | 8192 | default | default | 513.2 | 1 | 1.004 | 1 | 5 | 1 | 2 | 1 | 1.001 | 0.995 |
| skinny | 16 | 65536 | 1024 | default | default | 130 | 3 | 1.005 | 3 | 3 | 2 | 3 | 4 | 0.014 | 0.8085 |
| skinny | 16 | 65536 | 2048 | default | default | 258.1 | 2 | 1.001 | 2 | 2 | 1 | 2 | 2 | 0.047 | 0.6817 |
| skinny | 16 | 65536 | 4096 | default | default | 514.1 | 1 | 1.0 | 1 | 6 | 1 | 2 | 1 | 1.0 | 0.9966 |
| skinny | 16 | 131072 | 512 | default | default | 132 | 3 | 1.001 | 3 | 8 | 2 | 3 | 4 | 0.027 | 0.7869 |
| skinny | 16 | 131072 | 1024 | default | default | 260 | 2 | 1.0 | 2 | 2 | 1 | 2 | 2 | 0.086 | 0.7913 |
| skinny | 16 | 131072 | 2048 | default | default | 516.1 | 1 | 1.0 | 1 | 1 | 1 | 2 | 1 | 1.0 | 0.9978 |
| skinny | 64 | 32768 | 1920 | default | default | 124.2 | 3 | 1.001 | 3 | 6 | 3 | 4 | 5 | 0.027 | 0.6293 |
| skinny | 64 | 32768 | 3968 | default | default | 252.5 | 2 | 1.001 | 2 | 4 | 2 | 3 | 3 | 0.031 | 0.7528 |
| skinny | 64 | 32768 | 8064 | default | default | 509 | 1 | 1.0 | 1 | 8 | 1 | 2 | 2 | 1.0 | 0.9984 |
| skinny | 64 | 65536 | 896 | default | default | 120.1 | 3 | 1.001 | 3 | 8 | 3 | 4 | 5 | 0.046 | 0.7756 |
| skinny | 64 | 65536 | 1920 | default | default | 248.2 | 2 | 1.001 | 2 | 6 | 2 | 3 | 3 | 0.025 | 0.7995 |
| skinny | 64 | 65536 | 3968 | default | default | 504.5 | 1 | 1.0 | 1 | 8 | 1 | 2 | 2 | 1.0 | 0.9764 |
| skinny | 64 | 131072 | 384 | default | default | 112 | 3 | 1.001 | 4 | 6 | 3 | 4 | 5 | 0.106 | 0.7575 |
| skinny | 64 | 131072 | 896 | default | default | 240.1 | 2 | 1.0 | 2 | 3 | 2 | 3 | 3 | 0.053 | 0.7444 |
| skinny | 64 | 131072 | 1920 | default | default | 496.2 | 1 | 1.001 | 1 | 4 | 1 | 2 | 2 | 1.0 | 0.9941 |
| skinny | 256 | 32768 | 1792 | default | default | 128.9 | 3 | 1.0 | 3 | 4 | 2 | 3 | 4 | 0.082 | 0.8872 |
| skinny | 256 | 32768 | 3840 | default | default | 257.9 | 2 | 1.0 | 2 | 6 | 1 | 2 | 2 | 0.114 | 0.8847 |
| skinny | 256 | 32768 | 7936 | default | default | 515.9 | 1 | 1.0 | 1 | 4 | 1 | 2 | 1 | 1.0 | 0.9863 |
| skinny | 256 | 65536 | 768 | default | default | 128.4 | 3 | 1.001 | 3 | 6 | 2 | 3 | 4 | 0.156 | 0.8343 |
| skinny | 256 | 65536 | 1792 | default | default | 256.9 | 2 | 1.0 | 2 | 8 | 1 | 2 | 2 | 0.104 | 0.8237 |
| skinny | 256 | 65536 | 3840 | default | default | 513.9 | 1 | 1.0 | 1 | 6 | 1 | 2 | 1 | 1.0 | 1.0018 |
| skinny | 256 | 131072 | 256 | default | default | 128.1 | 3 | 1.0 | 3 | 8 | 2 | 3 | 4 | 0.329 | 0.8427 |
| skinny | 256 | 131072 | 768 | default | default | 256.4 | 2 | 1.0 | 2 | 6 | 1 | 2 | 2 | 0.185 | 0.8145 |
| skinny | 256 | 131072 | 1792 | default | default | 512.9 | 1 | 1.0 | 1 | 8 | 1 | 2 | 1 | 0.998 | 0.9855 |
