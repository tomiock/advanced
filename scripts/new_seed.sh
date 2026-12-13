#!/bin/bash
# Make configs for more seeds of existing runs:  scripts/new_seed.sh 1 configs/E4_*_s0.yaml
set -euo pipefail
seed=$1; shift
for f in "$@"; do
    out="${f%_s*.yaml}_s$seed.yaml"
    [ -e "$out" ] && { echo "exists: $out"; continue; }
    sed "s/^seed: .*/seed: $seed/" "$f" > "$out"
    grep -q "^seed: $seed$" "$out" || { rm "$out"; echo "no seed line in $f"; exit 1; }
    echo "$out"
done
