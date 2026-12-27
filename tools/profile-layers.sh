#!/usr/bin/env bash
# Run from repository root. Use a fresh directory so dispatches from different
# runs cannot be mixed. Keep rocprofv3 temporary files outside the source tree.
set -euo pipefail
unset HSA_OVERRIDE_GFX_VERSION
root=$(realpath -m "${1:?supply a new output directory}")
binary=$(realpath build-native-hip/muse-run)
model=$(realpath "${2:-.local/glimmer-target.mi50}")
mkdir "$root"
for pos in 2048 32768 131072; do
    for mode in pp tg; do
        args=(--model "$model" --capacity 131584 --chunk 128 --probe-pos "$pos" --max-tokens 4)
        if [[ $mode == pp ]]; then args+=(--probe-prefill); fi
        for pass in trace pmc ALU; do
            case $pass in
                trace) flags=(--kernel-trace) ;;
                pmc) flags=(--pmc SQ_WAVES_sum SQ_INSTS_VALU TCC_EA_RDREQ_sum TCC_EA_RDREQ_32B_sum
                            TCC_EA1_RDREQ_sum TCC_EA1_RDREQ_32B_sum) ;;
                ALU) flags=(--pmc VALUBusy VALUUtilization MemUnitBusy) ;;
            esac
            dest="$root/$pos$mode$pass"
            mkdir "$dest"
            echo "Profiling $dest" >&2
            (cd "$dest" && rocprofv3 -d "$dest" -f csv "${flags[@]}" -- "$binary" "${args[@]}") >"$dest/log" 2>&1
        done
    done
done
.venv/bin/python -m tools.profile_layers "$root" >"$root/layers.csv"
