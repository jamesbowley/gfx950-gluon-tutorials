| config | init | init order | flush | metric | first period / steady, per set |
|---|---|---|---|---|---|
| read100 | gpu | normal | none | ea_read_latency_cyc | 1.42 1.81 1.56 1.02 |
| read100 | gpu | normal | none | time_us | 1.52 1.72 1.50 1.00 |
| read100 | gpu | normal | read512 | ea_read_latency_cyc | 1.01 1.02 1.00 0.98 |
| read100 | gpu | normal | read512 | time_us | 1.02 0.98 0.99 1.00 |
| read100 | gpu | reverse | none | ea_read_latency_cyc | 0.86 0.82 1.06 1.36 |
| read100 | gpu | reverse | none | time_us | 0.94 0.90 1.17 1.59 |
| read100 | gpu | reverse | read512 | ea_read_latency_cyc | 1.00 1.01 0.99 0.98 |
| read100 | gpu | reverse | read512 | time_us | 1.02 1.00 0.99 0.99 |
| read100 | h2d | normal | none | ea_read_latency_cyc | 0.97 0.98 0.98 1.02 |
| read100 | h2d | normal | none | time_us | 1.17 1.02 0.99 0.99 |
| read100 | h2d | normal | read512 | ea_read_latency_cyc | 0.98 1.00 1.00 0.99 |
| read100 | h2d | normal | read512 | time_us | 1.03 1.03 0.98 1.00 |
| read100 | h2d | reverse | none | ea_read_latency_cyc | 0.96 1.01 0.95 0.97 |
| read100 | h2d | reverse | none | time_us | 1.17 0.98 1.07 1.03 |
| read100 | h2d | reverse | read512 | ea_read_latency_cyc | 1.00 1.02 1.02 1.00 |
| read100 | h2d | reverse | read512 | time_us | 1.03 1.01 1.04 1.02 |
| read32 | gpu | normal | none | ea_read_latency_cyc | 1.55 1.57 1.51 1.59 1.56 1.53 2.06 1.95 1.00 0.95 |
| read32 | gpu | normal | none | time_us | 1.46 1.33 1.34 1.33 1.32 1.31 1.64 1.63 0.97 1.00 |
| read32 | gpu | normal | read512 | ea_read_latency_cyc | 1.05 1.00 0.99 0.98 1.00 0.99 1.00 0.98 1.00 1.03 |
| read32 | gpu | normal | read512 | time_us | 1.15 0.99 0.99 1.01 0.99 1.02 1.01 0.98 1.01 0.99 |
| read32 | gpu | reverse | none | ea_read_latency_cyc | 0.98 1.01 1.00 0.99 0.84 0.83 0.88 0.86 1.40 1.42 |
| read32 | gpu | reverse | none | time_us | 1.09 0.95 0.96 0.96 0.93 0.94 0.94 0.96 1.35 1.33 |
| read32 | gpu | reverse | read512 | ea_read_latency_cyc | 1.07 0.99 0.99 0.98 0.97 0.99 0.97 0.98 1.03 1.02 |
| read32 | gpu | reverse | read512 | time_us | 1.15 0.99 1.01 1.00 1.03 1.02 0.99 0.99 1.01 1.01 |
| read32 | h2d | normal | none | ea_read_latency_cyc | 1.00 1.04 0.99 1.02 1.01 0.99 1.00 0.94 1.10 0.99 |
| read32 | h2d | normal | none | time_us | 1.61 1.00 1.02 1.01 0.98 1.00 0.99 1.03 1.05 1.04 |
| read32 | h2d | normal | read512 | ea_read_latency_cyc | 1.01 1.01 1.02 1.02 0.99 0.97 0.97 0.98 1.05 0.98 |
| read32 | h2d | normal | read512 | time_us | 1.09 0.99 0.99 1.00 1.00 0.99 1.01 1.02 1.07 1.03 |
| read32 | h2d | reverse | none | ea_read_latency_cyc | 0.97 1.01 0.98 1.01 1.02 1.00 1.01 1.03 1.01 1.01 |
| read32 | h2d | reverse | none | time_us | 1.49 1.00 1.00 1.00 1.01 1.00 1.02 1.01 1.06 1.02 |
| read32 | h2d | reverse | read512 | ea_read_latency_cyc | 0.98 0.96 1.02 1.03 0.96 1.01 1.00 1.02 1.04 1.01 |
| read32 | h2d | reverse | read512 | time_us | 1.15 0.97 1.02 1.01 1.02 0.99 1.02 1.01 1.09 1.01 |
| skinny | gpu | normal | none | ea_read_latency_cyc | 1.07 1.34 1.00 |
| skinny | gpu | normal | none | time_us | 1.31 1.43 1.00 |
| skinny | gpu | normal | read512 | ea_read_latency_cyc | 0.98 1.00 1.00 |
| skinny | gpu | normal | read512 | time_us | 0.95 0.92 1.02 |
| skinny | gpu | reverse | none | ea_read_latency_cyc | 0.60 0.56 0.92 |
| skinny | gpu | reverse | none | time_us | 0.80 0.83 1.27 |
| skinny | gpu | reverse | read512 | ea_read_latency_cyc | 0.98 1.00 0.98 |
| skinny | gpu | reverse | read512 | time_us | 0.94 0.94 1.00 |
| skinny | h2d | normal | none | ea_read_latency_cyc | 0.95 0.99 0.97 |
| skinny | h2d | normal | none | time_us | 1.03 0.94 0.99 |
| skinny | h2d | normal | read512 | ea_read_latency_cyc | 0.98 0.95 0.91 |
| skinny | h2d | normal | read512 | time_us | 0.94 0.93 1.01 |
| skinny | h2d | reverse | none | ea_read_latency_cyc | 0.94 0.97 0.96 |
| skinny | h2d | reverse | none | time_us | 1.06 0.93 1.02 |
| skinny | h2d | reverse | read512 | ea_read_latency_cyc | 0.95 0.98 0.94 |
| skinny | h2d | reverse | read512 | time_us | 0.94 0.93 1.01 |
| square | gpu | normal | none | ea_read_latency_cyc | 1.00 1.01 0.95 |
| square | gpu | normal | none | time_us | 1.03 1.03 1.02 |
| square | gpu | normal | read512 | ea_read_latency_cyc | 0.94 0.91 0.88 |
| square | gpu | normal | read512 | time_us | 1.04 1.03 1.03 |
| square | gpu | reverse | none | ea_read_latency_cyc | 0.64 0.76 0.92 |
| square | gpu | reverse | none | time_us | 1.03 1.02 1.03 |
| square | gpu | reverse | read512 | ea_read_latency_cyc | 0.93 0.96 0.96 |
| square | gpu | reverse | read512 | time_us | 1.01 1.02 1.03 |
| square | h2d | normal | none | ea_read_latency_cyc | 0.81 0.92 0.92 |
| square | h2d | normal | none | time_us | 1.05 1.04 1.05 |
| square | h2d | normal | read512 | ea_read_latency_cyc | 0.95 0.91 0.90 |
| square | h2d | normal | read512 | time_us | 1.03 1.02 1.02 |
| square | h2d | reverse | none | ea_read_latency_cyc | 0.80 0.91 0.90 |
| square | h2d | reverse | none | time_us | 1.06 1.05 1.05 |
| square | h2d | reverse | read512 | ea_read_latency_cyc | 0.94 0.92 0.92 |
| square | h2d | reverse | read512 | time_us | 1.03 1.03 1.03 |
