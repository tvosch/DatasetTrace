#!/bin/bash
# One-time setup of an Ubuntu 24.04 serving VM (SURF HPC Cloud) for the
# infini-gram-mini API + UI, and a measurement of how fast the attached volume
# answers random reads (the number that decides query latency once the index
# does not fit in RAM).
#
#   sudo bash scripts/vm/setup_vm.sh DEVICE [MOUNTPOINT]
#   e.g. sudo bash scripts/vm/setup_vm.sh /dev/vdb /data
#
# DEVICE is the attached volume (see `lsblk`). It is formatted (ext4) ONLY if
# it holds no filesystem yet; otherwise it is mounted as it is. Then:
#   1. installs Docker (+ compose plugin), fio, rsync, git
#   2. mounts DEVICE at MOUNTPOINT (default /data), adds it to /etc/fstab
#   3. fio: 4 KiB random reads at queue depth 1 and 32, on the volume and on
#      the root disk, with the page cache bypassed (direct I/O)
# Afterwards: copy an index to MOUNTPOINT/index/<name>/ and start the
# services (see scripts/vm/README.md).
set -euo pipefail

DEV=${1:?usage: setup_vm.sh DEVICE [MOUNTPOINT]}
MNT=${2:-/data}
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
[ -b "$DEV" ] || { echo "not a block device: $DEV"; lsblk; exit 1; }
if findmnt -n -S "$DEV" >/dev/null || [ "$DEV" = "$(findmnt -n -o SOURCE /)" ]; then
    echo "$DEV is already mounted ($(findmnt -n -o TARGET -S "$DEV")); not touching it"
fi

echo "== 1. packages"
apt-get update -y
apt-get install -y --no-install-recommends docker.io docker-compose-v2 fio rsync git ca-certificates
systemctl enable --now docker
[ -n "${SUDO_USER:-}" ] && usermod -aG docker "$SUDO_USER" && echo "added $SUDO_USER to group docker (log in again)"

echo "== 2. volume $DEV -> $MNT"
if ! findmnt -n -S "$DEV" >/dev/null; then
    if [ -z "$(blkid -o value -s TYPE "$DEV" || true)" ]; then
        echo "no filesystem on $DEV: creating ext4"
        mkfs.ext4 -q -L igm-data "$DEV"
    else
        echo "$DEV already has a $(blkid -o value -s TYPE "$DEV") filesystem: mounting it as is"
    fi
    mkdir -p "$MNT"
    uuid=$(blkid -o value -s UUID "$DEV")
    grep -q "$uuid" /etc/fstab || echo "UUID=$uuid $MNT ext4 defaults,noatime,nofail 0 2" >> /etc/fstab
    mount "$MNT"
fi
mkdir -p "$MNT/index"
[ -n "${SUDO_USER:-}" ] && chown "$SUDO_USER": "$MNT/index"
df -h "$MNT" /

echo "== 3. random-read latency (direct I/O, 4 KiB; 30 s each)"
lat() {  # dir label depth
    local f="$1/fio-test.bin"
    fio --name=rr --filename="$f" --size=8G --rw=randread --bs=4k --direct=1 \
        --ioengine=libaio --iodepth="$3" --time_based --runtime=30 --group_reporting \
        --output-format=json > /tmp/fio.json 2>/dev/null
    python3 - "$2" "$3" <<'PY'
import json, sys
j = json.load(open("/tmp/fio.json"))["jobs"][0]["read"]
p = j["clat_ns"]["percentile"]
print(f"  {sys.argv[1]:<12} depth {sys.argv[2]:>2}: {j['iops']:>9.0f} IOPS, "
      f"latency p50 {p['50.000000']/1e3:7.0f} us, p99 {p['99.000000']/1e3:7.0f} us")
PY
}
for d in 1 32; do lat "$MNT" volume $d; done
for d in 1 32; do lat /var/tmp rootdisk $d; done
rm -f "$MNT/fio-test.bin" /var/tmp/fio-test.bin
cat <<EOF
For comparison, Snellius node-local NVMe: ~80-100 us at depth 1. One count
query takes very roughly (query bytes x 10) dependent reads that miss RAM.
Free RAM for the page cache: $(free -g | awk '/Mem:/ {print $2}') GB total.
EOF
