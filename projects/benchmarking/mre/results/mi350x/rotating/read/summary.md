Cold from (>= 0.95): every larger r has HBM/D >= 0.95. Plateau: every larger r within 0.5% of the HBM/D at the largest r (time: within 0.3%).

| kind | order | load | store | D (MiB) | cold from (>= 0.95) | plateau HBM/D | HBM/D at plateau from | time at plateau from | any-order rule r | 2L rule r | HBM/D at r=1 | time r=1 / cold |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| read | fwd | .cg | default | 64 | 5.0 | 0.975 | 8.0 | 8.0 | 5.00 | 8.00 | 0.745 | 0.823 |
| read | fwd | .cg | default | 100 | 3.5 | 0.985 | 8.0 | 8.0 | 3.56 | 5.12 | 0.894 | 0.936 |
| read | fwd | .cg | default | 256 | 1.0 | 0.994 | 5.0 | 5.0 | 2.00 | 2.00 | 0.951 | 0.967 |
| read | fwd | default | default | 64 | 4.5 | 1.001 | 5.0 | 8.0 | 5.00 | 8.00 | 0.001 | 0.884 |
| read | fwd | default | default | 100 | 3.0 | 1.001 | 3.25 | 8.0 | 3.56 | 5.12 | 0.001 | 0.880 |
| read | fwd | default | default | 256 | 1.25 | 1.0 | 1.5 | 1.5 | 2.00 | 2.00 | 0.645 | 0.890 |
| read | alt | .cg | default | 64 | 2.75 | 0.984 | 8.0 | 8.0 | 5.00 | 8.00 | 0.891 | 0.934 |
| read | alt | .cg | default | 100 | 2.75 | 0.99 | 6.0 | 8.0 | 3.56 | 5.12 | 0.954 | 0.975 |
| read | alt | .cg | default | 256 | 1.0 | 0.997 | 4.0 | 5.5 | 2.00 | 2.00 | 0.976 | 0.991 |
| read | alt | default | default | 64 | 5.0 | 1.001 | 5.0 | 4.5 | 5.00 | 8.00 | 0.001 | 0.887 |
| read | alt | default | default | 100 | 3.25 | 1.001 | 4.0 | 4.0 | 3.56 | 5.12 | 0.001 | 0.879 |
| read | alt | default | default | 256 | 2.0 | 1.0 | 2.0 | 2.0 | 2.00 | 2.00 | 0.222 | 0.869 |
