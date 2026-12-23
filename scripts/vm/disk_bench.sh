#!/bin/bash
# How fast a disk answers random reads: the number that decides first-time
# query latency once the index is not in RAM. Safe on a disk in use: it only
# writes one test file (SIZE, default 8G) in DIR and deletes it afterwards.
#
#   bash scripts/vm/disk_bench.sh DIR [DIR...]
#   e.g. bash scripts/vm/disk_bench.sh /mnt/scratch /var/tmp
#
# Installs fio if missing (sudo). 4 KiB random reads with the page
# cache bypassed (direct I/O), at queue depth 1 (one query: reads one after
# another) and 32 (many reads at once, e.g. several users), 30 s each.
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: disk_bench.sh DIR [DIR...]"; exit 1; }
command -v fio > /dev/null || sudo apt-get install -y fio
SIZE=${SIZE:-8G}
OUT=$(mktemp)
trap 'rm -f "$OUT"' EXIT

for dir in "$@"; do
    f="$dir/igm-fio-test.bin"
    echo "== $dir ($(df -h "$dir" | awk 'NR==2 {print $1 ", " $4 " free"}'))"
    for depth in 1 32; do
        fio --name=rr --filename="$f" --size="$SIZE" --rw=randread --bs=4k --direct=1 \
            --ioengine=libaio --iodepth="$depth" --time_based --runtime=30 \
            --group_reporting --output-format=json > "$OUT" 2>/dev/null
        python3 - "$depth" "$OUT" <<'PY'
import json, sys
j = json.load(open(sys.argv[2]))["jobs"][0]["read"]
p = j["clat_ns"]["percentile"]
print(f"  depth {sys.argv[1]:>2}: {j['iops']:>9.0f} reads/s, "
      f"latency p50 {p['50.000000']/1e3:7.0f} us, p99 {p['99.000000']/1e3:7.0f} us")
PY
    done
    rm -f "$f"
done
cat <<EOF
Reference (depth 1, p50): Snellius node-local NVMe ~80-100 us. A first-time
count query makes very roughly 500-1100 dependent reads per shard, so
p50 x 1000 is a rough first-query time per shard (e.g. 100 us -> 0.1 s,
1 ms -> 1 s). Repeated queries come from RAM.
RAM for the page cache: $(free -g | awk '/Mem:/ {print $2}') GB total, $(free -g | awk '/Mem:/ {print $7}') GB available.
EOF
