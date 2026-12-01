#!/bin/bash
# The BMC's sensors, logged with wall-clock times, for stop_thermal.py. Runs on the HOST (the container has no
# /dev/ipmi0), as root:
#
#     sudo projects/benchmarking/mre/ipmi_log.sh [out.csv] [min period s]      # stop it with Ctrl-C
#
# Default out: results/stop/thermal/ipmi.csv next to this script (the repo is bind-mounted at the same path in the
# container). Every sweep reads all Temperature, Fan, Current, Voltage and Power Supply sensors, and the DCMI power
# reading where the BMC has one, then appends one line per numeric reading:
#     wall_s,sensor,value,unit
# plus a pseudo-sensor _sweep_s (how long the sweep took). The SDR is dumped once to a cache file, so each
# sweep only reads the values. Readings are as the BMC reports them (whole degrees for most temperatures).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$HERE/results/stop/thermal/ipmi.csv}"
PERIOD="${2:-2}"
mkdir -p "$(dirname "$OUT")"
SDR="$(mktemp /tmp/ipmi_sdr.XXXXXX)"
trap 'rm -f "$SDR"; echo "ipmi_log: stopped, $(wc -l < "$OUT") lines in $OUT"; exit 0' INT TERM
if ipmitool sdr dump "$SDR" > /dev/null 2>&1; then CACHE=(-S "$SDR"); else CACHE=(); fi
DCMI=0
ipmitool dcmi power reading > /dev/null 2>&1 && DCMI=1
[ -s "$OUT" ] || echo "wall_s,sensor,value,unit" > "$OUT"
echo "ipmi_log: -> $OUT, every >= ${PERIOD} s, SDR cache: ${#CACHE[@]}, DCMI power: $DCMI"
while true; do
    t0=$(date +%s.%N)
    {
        for ty in Temperature Fan Current Voltage "Power Supply"; do
            ipmitool "${CACHE[@]}" sdr type "$ty" 2>/dev/null
        done
    } | awk -F'|' -v t="$t0" '
        NF >= 5 {
            name = $1; gsub(/^ +| +$/, "", name); gsub(/,/, ";", name)
            v = $5; gsub(/^ +| +$/, "", v)
            n = split(v, p, " ")
            if (n >= 1 && p[1] ~ /^-?[0-9.]+$/) {
                unit = ""; for (i = 2; i <= n; i++) unit = unit (i > 2 ? " " : "") p[i]
                printf "%s,%s,%s,%s\n", t, name, p[1], unit
            }
        }' >> "$OUT"
    if [ $DCMI -eq 1 ]; then
        ipmitool dcmi power reading 2>/dev/null | awk -v t="$t0" -F: '
            /Instantaneous power reading/ { gsub(/[^0-9.]/, "", $2); printf "%s,DCMI power,%s,Watts\n", t, $2 }' >> "$OUT"
    fi
    t1=$(date +%s.%N)
    dt=$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.3f", b - a }')
    echo "$t0,_sweep_s,$dt,s" >> "$OUT"
    rest=$(awk -v d="$dt" -v p="$PERIOD" 'BEGIN { r = p - d; printf "%.3f", (r > 0 ? r : 0) }')
    sleep "$rest"
done
