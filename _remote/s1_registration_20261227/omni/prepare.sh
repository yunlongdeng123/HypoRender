#!/bin/bash
set -eu -o pipefail
O=/root/autodl-tmp/_wsjob/scene065_consistency_20261221/omni
G=/root/autodl-tmp/_wsjob/s1_registration_20261227/omni
W="$G/cache/full_040000.pt"
H=a2b4bb7b169c342ae398e933254573a844e1ac16e195b5897738757e32226911
mkdir -p "$G/cache"
test "$(findmnt -n -o FSTYPE /cloud/cloud-s3fs)" = fuse.s3fs
test "$(sha256sum "$O/plan.json" | cut -d' ' -f1)" = 9901c539af718c2e4e5177794f1cb412a8715d782ecb65abacc0418098d4ff66
test "$(df -B1 --output=avail "$G" | tail -1)" -gt 6000000000
if ! test -e "$W"; then
    T=$(mktemp "$G/cache/full_040000.part.XXXXX")
    cp --reflink=auto "$O/full_040000.pt" "$T"
    echo "$H  $T" | sha256sum -c -
    ln "$T" "$W"
    unlink "$T"
fi
echo "$H  $W" | sha256sum -c -
