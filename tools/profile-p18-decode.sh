#!/usr/bin/env bash
# Collect two passes for each build. The counters serialize kernels, so use
# dispatch durations from the independent trace pass for effective bandwidth.
set -euo pipefail
unset HSA_OVERRIDE_GFX_VERSION
root=$(realpath "${1:?supply output directory}")
model=$(realpath .local/glimmer-target.mi50)
shift
for variant in "${@:-base}"; do
    case "$variant" in
        base) binary="$root/base"; prefix="" ;;
        pair) binary="$root/pair"; prefix="pair-" ;;
        single) binary="$root/single/muse-run"; prefix="single-" ;;
        *) echo "expected base, pair or single" >&2; exit 1 ;;
    esac
    for pass in trace pmc; do
        dest="$root/$prefix$pass"
        mkdir "$dest"
        flags=(--kernel-trace)
        if [[ $pass == pmc ]]; then
            flags=(--pmc TCC_EA_RDREQ_sum TCC_EA_RDREQ_32B_sum TCC_EA1_RDREQ_sum TCC_EA1_RDREQ_32B_sum)
        fi
        (cd "$dest" && rocprofv3 -d "$dest" -f csv "${flags[@]}" -- "$binary" \
            --model "$model" --chunk 512 --capacity 33024 --adaptive-split-k \
            --max-tokens 5 --probe-pos 32768 >log 2>&1)
    done
done
