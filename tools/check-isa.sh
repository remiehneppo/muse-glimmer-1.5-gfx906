#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
R="${ROCM_PATH:-/opt/rocm}"
out="${1:-build-hip/isa}"
rm -rf "$out"
mkdir -p "$out"
revision=$(python3 -c 'import json, pathlib; print(json.loads(pathlib.Path("tools/target.json").read_text())["revision"])')

for unit in probe unpack norm swiglu gemm w4a16; do
    stem="$out/$unit"
    flags=()
    if [[ $unit == norm || $unit == swiglu ]]; then
        flags=(-ffp-contract=off)
    fi
    if [[ $unit == gemm || $unit == w4a16 ]]; then
        flags=(-ffp-contract=off "-DMUSE_REVISION=\"$revision\"")
    fi
    "$R/lib/llvm/bin/clang++" --rocm-path="$R" --offload-arch=gfx906 -O3 -std=gnu++20 \
        "${flags[@]}" -Isrc -x hip --cuda-device-only --no-gpu-bundle-output "src/$unit.hip.cpp" -o "$stem.hsaco"
    "$R/lib/llvm/bin/llvm-readelf" -hn "$stem.hsaco" > "$stem.metadata"
    "$R/lib/llvm/bin/llvm-objdump" -d "$stem.hsaco" > "$stem.isa"
    grep -q 'gfx906' "$stem.metadata"
    awk '/\.wavefront_size:/ {if ($2 != 64) exit 1; ++waves}
         END {if (!waves) exit 1; print FILENAME, waves, "Wave64 kernels"}' "$stem.metadata"
done

grep -q 'v_dot2_f32_f16' "$out/probe.isa"
grep -q 'v_dot4_i32_i8' "$out/probe.isa"
grep -q 'v_dot4_i32_i8' "$out/gemm.isa"

for width in 1 2 4; do
    op=global_load_dword
    if [[ $width != 1 ]]; then op+="x$width"; fi
    awk -v name="expandILj${width}E" -v op="$op" '
        />:/ {active = index($0, name)}
        active && $1 == op {found = 1}
        END {exit !found}' "$out/unpack.isa"
done

grep -q 'v_rndne_f32' "$out/norm.isa"
grep -q 'v_cvt_f16_f32' "$out/norm.isa"
grep -q 'v_rndne_f32' "$out/swiglu.isa"
grep -q 'v_cvt_f16_f32' "$out/swiglu.isa"

# Verify zero register spill (private_segment_fixed_size == 0) on all dispatched gemm and w4a16 kernels.
for pat in 'small_m_gemm' 'gemm_prefillILj8E' 'gemm_prefillILj16E' 'gemm_prefillILj32ELj64E' 'gemm_prefillILj64ELj64E'; do
    awk -v pat="$pat" '
        /\.name:/ {active = ($0 ~ pat)}
        active && /\.private_segment_fixed_size:/ {++seen; if ($2 != 0) {print "unexpected private segment spill in", pat, $0; exit 1}}
        END {if (!seen) {print "missing kernel pattern", pat; exit 1}}' "$out/gemm.metadata"
done
awk '/\.private_segment_fixed_size:/ {if ($2 != 0) {print "unexpected private segment spill in", FILENAME; exit 1}}' "$out/w4a16.metadata"
grep -q 'w4a16_gemm' "$out/w4a16.metadata"
