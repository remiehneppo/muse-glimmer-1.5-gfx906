#!/usr/bin/env bash
# Run from the repo root. Separate traced kernel timings from wall benchmarks.
set -euo pipefail
unset HSA_OVERRIDE_GFX_VERSION
root=$(realpath -m "${1:?supply a new output directory}")
binary=$(realpath build-native-hip/muse-run)
model=$(realpath "${2:-.local/glimmer-target.mi50}")
mkdir "$root"
for policy in adaptive fixed; do
    for pos in 32768 2048 131072; do
        for mode in tg pp; do
            args=(--model "$model" --capacity 131584 --chunk 128 --probe-pos "$pos" --max-tokens 8)
            if [[ $policy == adaptive ]]; then args+=(--adaptive-split-k); fi
            if [[ $mode == pp ]]; then args+=(--probe-prefill); fi
            dest="$root/$policy$pos$mode"
            mkdir "$dest"
            echo "Profiling $dest" >&2
            (cd "$dest" && rocprofv3 -d "$dest" -f csv --kernel-trace -- "$binary" "${args[@]}") >"$dest/log" 2>&1
        done
    done
done
.venv/bin/python -m tools.compare_layers "$root" >"$root/layers.csv"
for pos in 2048 32768 131072; do
    for policy in fixed adaptive; do
        args=(--model "$model" --capacity 131584 --chunk 128 --probe-pos "$pos" --max-tokens 128)
        if [[ $policy == adaptive ]]; then args+=(--adaptive-split-k); fi
        "$binary" "${args[@]}" >>"$root/decode.jsonl"
    done
done
