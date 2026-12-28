#!/usr/bin/env bash
# Run from the repository root. Resume completed jobs, preserving partial logs.
set -eu
unset HSA_OVERRIDE_GFX_VERSION
export PATH="${ROCM_PATH:-/opt/rocm}/bin:$PATH"
out=${1:-.local/p14}
mkdir -p "$out"
exec 9>"$out/lock"
flock -n 9
py=.venv/bin/python
bin=build-native-hip/muse-run
failed=0
run() {
    local name=$1
    shift
    if [[ -f "$out/$name.ok" ]]; then return; fi
    echo "$(date -Is) start $name"
    if "$@" > "$out/$name.partial" 2>"$out/$name.err"; then
        mv "$out/$name.partial" "$out/$name.jsonl"
        touch "$out/$name.ok"
        echo "$(date -Is) done $name"
    else
        echo "$(date -Is) failed $name"
        failed=1
    fi
}
run lds bash tools/experiments/p14-lds.sh
run trace "$py" -m tools.verify_gpu_trace .local/glimmer-target.mi50 .local/fixtures/vi/grouped --kv-mode q4
run dflash-parity "$bin" --model .local/glimmer-target.mi50 --assistant .local/glimmer-assistant.mi50 --capacity 8192 --max-tokens 64 --adaptive-split-k --ids 200000,40,104,324,10733,159276,1556,198 --test-dflash
for pos in 32768 65536 131072 262144 1048447; do
    run "probe-$pos" "$bin" --model .local/glimmer-target.mi50 --adaptive-split-k --probe-pos "$pos" --capacity "$((pos+128))" --chunk 128 --max-tokens 32
done
run tune "$py" -m tools.tune_prefill --backend hip --ops gate_up,down --ms 4,8,16,128,256,512 --warmup 2 --repeats 6 --output "$out/tune.json"
run profile tools/compare-layers.sh "$out/profile-$(date +%s)"
run stream "$py" -m tools.verify_p14 --check-cancel
for distance in 4096 512; do
    run "edit-$distance" "$py" -m tools.verify_p14 --size 32768 --edit-distance "$distance" --schedule adaptive --modes lookup --allow-miss
done
for size in 8192 32768 65536 131072; do
    for mode in lookup dflash cost hybrid; do
        run "$mode-$size" "$py" -m tools.bench_p14 --candidate "$mode" --size "$size"
    done
done
"$py" -m tools.report_p14 "$out" > "$out/summary.jsonl"
exit "$failed"
