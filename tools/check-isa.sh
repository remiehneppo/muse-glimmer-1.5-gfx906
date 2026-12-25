#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
R="${ROCM_PATH:-/opt/rocm}"
out="${1:-build-hip/isa}"
mkdir -p "$out"
revision=$(python3 -c 'import json, pathlib; print(json.loads(pathlib.Path("tools/target.json").read_text())["revision"])')
for unit in probe bench unpack norm gate_up swiglu down ffn; do
    stem="$out/$unit"
    flags=()
    if [[ $unit == norm || $unit == swiglu ]]; then flags=(-ffp-contract=off); fi
    if [[ $unit == bench || $unit == ffn || $unit == down || $unit == gate_up ]]; then
        flags=(-ffp-contract=off "-DMUSE_REVISION=\"$revision\"" '-DMUSE_FLAGS="isa"')
    fi
    "$R/lib/llvm/bin/clang++" --rocm-path="$R" --offload-arch=gfx906 -O3 -std=gnu++20 \
        "${flags[@]}" -Isrc -x hip --cuda-device-only --no-gpu-bundle-output "src/$unit.hip.cpp" -o "$stem.hsaco"
    "$R/lib/llvm/bin/llvm-readelf" -hn "$stem.hsaco" > "$stem.metadata"
    "$R/lib/llvm/bin/llvm-objdump" -d "$stem.hsaco" > "$stem.isa"
    grep -q 'gfx906' "$stem.metadata"
    [[ $unit == unpack || $unit == norm || $unit == swiglu ]] || grep -q 'v_dot4_i32_i8' "$stem.isa"
    awk '/\.wavefront_size:/ {if ($2 != 64) exit 1; ++waves}
         END {if (!waves) exit 1; print FILENAME, waves, "Wave64 kernels"}' "$stem.metadata"
done
grep -q 'v_dot2_f32_f16' "$out/probe.isa"
test "$(grep -c '\.wavefront_size:' "$out/bench.metadata")" -eq 42
grep -q audit_dots "$out/bench.metadata"
# Require both dot4 instructions in each kernel independently.
for kernel in audit_dots audit_local 'gemv.*ModeE1E' 'gemv.*ModeE3E'; do
    awk -v name="$kernel" '/>:/ {active = $0 ~ name}
         active && /v_dot4_i32_i8/ {++count}
         END {exit !(count >= 2)}' "$out/bench.isa"
done
test "$(grep -c '\.wavefront_size:' "$out/unpack.metadata")" -eq 4
for width in 1 2 4; do
    op=global_load_dword
    if [[ $width != 1 ]]; then op+="x$width"; fi
    awk -v name="expandILj${width}E" -v op="$op" '
        />:/ {active = index($0, name)}
        active && $1 == op {found = 1}
        END {exit !found}' "$out/unpack.isa"
done
test "$(grep -c '\.wavefront_size:' "$out/norm.metadata")" -eq 3
grep -q 'v_rndne_f32' "$out/norm.isa"
grep -q 'v_cvt_f16_f32' "$out/norm.isa"
# Inspect each specialization so a wide load in another kernel cannot satisfy the test.
for groups in 16 26 78; do
    for lanes in 8 16 32 64; do
        case $lanes in
            8) op=global_load_dwordx4; dots=8 ;;
            16) op=global_load_dwordx2; dots=4 ;;
            *) op=global_load_dword; dots=2 ;;
        esac
        name="tiled_gemvILj${lanes}ELj${groups}E"
        awk -v name="$name" -v op="$op" -v dots="$dots" '
            />:/ {active = index($0, name)}
            active && $1 == op {load = 1}
            active && $1 == "v_dot4_i32_i8" {++n}
            END {if (!load || n < dots) {print "invalid GEMV ISA", name; exit 1}}' "$out/bench.isa"
        awk -v name="$name" '
            /\.name:/ {active = index($0, name)}
            active && /\.private_segment_fixed_size:/ {ok = ($2 == 0)}
            END {if (!ok) {print "unexpected private segment", name; exit 1}}' "$out/bench.metadata"
    done
done
# The (1,0) pipeline reuses tiled_gemv<32, Groups> above.
for groups in 16 26 78; do
    for unroll in 1 2 4; do
        for depth in 0 1 2; do
            if [[ $unroll == 1 && $depth == 0 ]]; then continue; fi
            name="pipeline_gemvILj${groups}ELj${unroll}ELj${depth}E"
            awk -v name="$name" -v unroll="$unroll" '
                />:/ {active = index($0, name)}
                active && $1 == "v_dot4_i32_i8" {++n}
                END {if (n < 2 * unroll) {print "missing pipeline dot4", name; exit 1}}' "$out/bench.isa"
            awk -v name="$name" '
                /\.name:/ {active = index($0, name)}
                active && /\.private_segment_fixed_size:/ {ok = ($2 == 0)}
                END {if (!ok) {print "unexpected private segment", name; exit 1}}' "$out/bench.metadata"
        done
    done
done
# Gate/up has one single-branch and one paired kernel for each numerical mode.
test "$(grep -c '\.wavefront_size:' "$out/gate_up.metadata")" -eq 6
for branches in 1 2; do
    for mode in 0 1 2; do
        grep -q "project_pair.*ModeE${mode}ELj${branches}E" "$out/gate_up.metadata"
    done
    awk -v name="project_pair.*ModeE1ELj${branches}E" -v n="$branches" '
        />:/ {active = $0 ~ name}
        active && /v_dot4_i32_i8/ {++count}
        END {exit !(count >= 2*n)}' "$out/gate_up.isa"
done
test "$(grep -c '\.wavefront_size:' "$out/swiglu.metadata")" -eq 4
grep -q 'v_rndne_f32' "$out/swiglu.isa"
grep -q 'v_cvt_f16_f32' "$out/swiglu.isa"
for mode in 0 1 2; do
    grep -q "down_partial.*ModeE${mode}E" "$out/down.metadata"
done
grep -q 'post_norm' "$out/down.metadata"
grep -q 'separate_partial' "$out/down.metadata"
awk '/>:/ {active = /down_partial.*ModeE1E/}
     active && /v_dot4_i32_i8/ {++count}
     END {exit !(count >= 2)}' "$out/down.isa"
for kernel in process project_pair activate down_a8 down_partial down_only separate_partial post_norm; do
    grep -q "$kernel" "$out/ffn.metadata"
done
grep -q 'v_rndne_f32' "$out/ffn.isa"
