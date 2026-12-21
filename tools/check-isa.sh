#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
R="${ROCM_PATH:-/opt/rocm}"
out="${1:-build-hip/isa}"
mkdir -p "$out"
for unit in src/engine src/probe tests/kernels; do
    stem="$out/$(basename "$unit")"
    "$R/lib/llvm/bin/clang++" --rocm-path="$R" --offload-arch=gfx906 -O3 -std=c++20 \
        -Isrc -x hip --cuda-device-only --no-gpu-bundle-output "$unit.hip.cpp" -o "$stem.hsaco"
    "$R/lib/llvm/bin/llvm-readelf" -hn "$stem.hsaco" > "$stem.metadata"
    "$R/lib/llvm/bin/llvm-objdump" -d "$stem.hsaco" > "$stem.isa"
    grep -q 'gfx906' "$stem.metadata"
    grep -q 'v_dot4_i32_i8' "$stem.isa"
    awk '/\.wavefront_size:/ {if ($2 != 64) exit 1; ++waves}
         END {if (!waves) exit 1; print FILENAME, waves, "Wave64 kernels"}' "$stem.metadata"
done
grep -q 'v_dot2_f32_f16' "$out/probe.isa"
