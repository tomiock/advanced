#!/bin/bash
# Run configs in order, one per GPU; a GPU takes the next config as soon as it is done with the last one.
#   nohup scripts/queue.sh "4 5 6 7" configs/E4_*_s0.yaml configs/E3_*_s0.yaml > outputs/queue.log 2>&1 &
# Finished runs (results/<run>.json exists) are skipped, interrupted ones resume, a crashed one is retried twice.
cd "$(dirname "$0")/.." && source scripts/env.sh
gpus=$1; shift
mkdir -p outputs
# Run from a frozen copy, so that editing the repo does not change runs that start later.
code=$(mktemp -d "$PWD/outputs/code_XXXXXX"); cp -r src scripts configs "$code"; export PYTHONPATH=$code:$PYTHONPATH
todo=$(mktemp); printf '%s\n' "$@" > "$todo"
next() { flock "$todo.lock" sh -c "head -n1 '$todo'; sed -i 1d '$todo'"; }
worker() {
    while config=$(next); [ -n "$config" ]; do
        run=$(basename "$config" .yaml)
        [ -e "results/$run.json" ] && { echo "$(date '+%F %T') gpu $1 skip $run (done)"; continue; }
        for try in 1 2 3; do
            # Shared node: wait until nobody else is on this GPU.
            until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1")" -lt 1000 ]; do sleep 60; done
            echo "$(date '+%F %T') gpu $1 start $run (try $try)"
            if CUDA_VISIBLE_DEVICES=$1 python -W ignore "$code/scripts/train.py" "$code/$config" >> "outputs/$run.log" 2>&1; then
                echo "$(date '+%F %T') gpu $1 done  $run: $(tail -n1 "outputs/$run.log")"; break
            fi
            echo "$(date '+%F %T') gpu $1 FAILED $run: $(grep -E 'Error' "outputs/$run.log" | tail -n1)"; sleep 30
        done
    done
}
for g in $gpus; do worker "$g" & done
wait
echo "$(date '+%F %T') queue finished"
rm -f "$todo" "$todo.lock"; rm -rf "$code"
