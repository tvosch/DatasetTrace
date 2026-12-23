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
    at=$(findmnt -n -o TARGET -S "$DEV" | head -1)
    echo "$DEV is already mounted ($at); not touching it"
    # Index goes on that disk: MOUNTPOINT must be where it is mounted.
    [ "$at" = "$MNT" ] || { echo "pass its mountpoint: setup_vm.sh $DEV $at"; exit 1; }
fi

echo "== 1. packages"
apt-get update -y
apt-get install -y --no-install-recommends fio rsync git ca-certificates
# Keep an existing Docker (e.g. docker-ce from a Research Cloud image):
# docker.io would conflict with it.
if command -v docker > /dev/null; then
    echo "docker already installed: $(docker --version)"
    docker compose version > /dev/null 2>&1 || apt-get install -y docker-compose-v2 ||
        echo "WARNING: no 'docker compose' plugin; install it for your Docker"
else
    apt-get install -y --no-install-recommends docker.io docker-compose-v2
fi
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

echo "== 3. random-read latency"
bash "$(dirname "$0")/disk_bench.sh" "$MNT" /var/tmp
