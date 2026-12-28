#!/usr/bin/env bash
set -eu
c=$(mktemp -d)
trap 'rm -rf "$c"' EXIT
cp src/{gqa_tile_q4.hpp,wave_attention.hpp,kv_q4.hip.cpp} "$c/"
patch -s -d "$c" -p1 <tools/experiments/p14-lds.patch
llvm=/opt/rocm/lib/llvm/bin
flags=(--offload-arch=gfx906 -O3 -std=gnu++20 -ffp-contract=off -Isrc -x hip "$c/kv_q4.hip.cpp")
"$llvm/clang++" "${flags[@]}" --cuda-device-only --no-gpu-bundle-output -o "$c/kv.hsaco"
"$llvm/llvm-readelf" -hn "$c/kv.hsaco" >"$c/meta"
awk '/\.wavefront_size:/ {if ($2 != 64) exit 1; ++waves} /\.private_segment_fixed_size:/ {if ($2 != 0) exit 1; ++sizes} END {if (!waves || sizes != waves) exit 1}' "$c/meta"
"$llvm/clang++" "${flags[@]}" -o "$c/paired" -Wl,-rpath,/opt/rocm/lib
unset HSA_OVERRIDE_GFX_VERSION
"$c/paired"
