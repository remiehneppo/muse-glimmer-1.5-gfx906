#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
R="${ROCM_PATH:-/opt/rocm}"
out="${1:-build-native-hip/isa}"
if [[ -z "$out" || "$out" == "/" || "$out" == "." || "$out" == ".." || "$out" != */isa && "$out" != "isa" ]]; then
    echo "error: unsafe output directory: '$out' (must end with /isa)" >&2
    exit 2
fi
rm -rf "$out"
mkdir -p "$out"
revision=$(python3 -c 'import json, pathlib; print(json.loads(pathlib.Path("tools/target.json").read_text())["revision"])')

for unit in probe unpack norm swiglu gemm w4a16 lm_head attention kv_q4 muse_run spec_sampling bench_dflash_context bench_vision; do
    source_file="src/$unit.hip.cpp"
    if [[ $unit == spec_sampling ]]; then source_file="tests/spec_sampling.hip.cpp"; fi
    if [[ $unit == bench_dflash_context ]]; then source_file="tools/bench_dflash_context.hip.cpp"; fi
    if [[ $unit == bench_vision ]]; then source_file="tools/bench_vision.hip.cpp"; fi
    stem="$out/$unit"
    flags=()
    if [[ $unit == spec_sampling ]]; then
        flags+=(-UNDEBUG)
    else
        flags+=(-DNDEBUG)
    fi
    if [[ $unit != probe && $unit != unpack ]]; then
        flags+=(-ffp-contract=off)
    fi
    if [[ $unit == gemm || $unit == w4a16 || $unit == lm_head || $unit == muse_run || $unit == bench_dflash_context || $unit == bench_vision ]]; then
        flags+=("-DMUSE_REVISION=\"$revision\"")
    fi
    "$R/lib/llvm/bin/clang++" --rocm-path="$R" --offload-arch=gfx906 -O3 -std=gnu++20 \
        "${flags[@]}" -Isrc -x hip --offload-device-only --no-gpu-bundle-output "$source_file" -o "$stem.hsaco"
    "$R/lib/llvm/bin/llvm-readelf" -hn "$stem.hsaco" > "$stem.metadata"
    "$R/lib/llvm/bin/llvm-objdump" -d "$stem.hsaco" > "$stem.isa"
    grep -Eq 'Flags:.*gfx906' "$stem.metadata"
    awk -v unit="$unit" '/\.name:/ {kernel = $2}
         /\.wavefront_size:/ {if ($2 != 64) exit 1; ++waves}
         /\.private_segment_fixed_size:/ {
             ++sizes
             if ($2 != 0) {print FILENAME, kernel, "private segment bytes:", $2; exit 1}
         }
         /\.uses_dynamic_stack:/ {
             ++dyn_stacks
             if ($2 != "false") {print FILENAME, kernel, "uses_dynamic_stack:", $2; exit 1}
         }
         /\.vgpr_spill_count:/ {
             ++vgpr_spills
             if ($2 != 0) {print FILENAME, kernel, "vgpr_spill_count:", $2; exit 1}
         }
         /\.sgpr_spill_count:/ {
             ++sgpr_spills
             if ($2 != 0) {
                 allowed = 0
                 if (unit == "gemm" && index(kernel, "small_m_gemmILj16E") && $2 <= 65) allowed = 1
                 if (!allowed) {print FILENAME, kernel, "sgpr_spill_count:", $2; exit 1}
                 ++allowlisted_sgpr
             }
         }
         END {if (!waves || sizes != waves || dyn_stacks != waves || vgpr_spills != waves || sgpr_spills != waves) exit 1;
              if (allowlisted_sgpr > 0) print FILENAME, waves, "Wave64 kernels, zero VGPR spill (" allowlisted_sgpr " allowlisted SGPR " (allowlisted_sgpr == 1 ? "spill" : "spills") ")";
              else print FILENAME, waves, "Wave64 kernels, zero spill"}' "$stem.metadata"
done
for pat in 'gemm_prefill' 'w4a16_splitg_fdot2' 'topk_stage1' '6vision7gemm_a8' '6vision5flash'; do
    grep -q "$pat" "$out/muse_run.metadata"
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

# Guard against accidentally dropping coverage of the deployed kernels.
for pat in 'interleaved_gemvILj16E' 'small_m_gemm' 'gemm_prefillILj8E' 'gemm_prefillILj16E' 'gemm_prefillILj32ELj64E' 'gemm_prefillILj64ELj64E'; do
    grep -q "$pat" "$out/gemm.metadata"
done
grep -q 'w4a16_gemm' "$out/w4a16.metadata"
grep -q 'tiled_lm_head_greedy_stage1' "$out/muse_run.metadata"
grep -q 'gemm_splitg_smallm' "$out/muse_run.metadata"
grep -q 'VerifyArgmaxStore' "$out/muse_run.metadata"
grep -q 'batched_post_norm_res_pre_norm_a8' "$out/muse_run.metadata"
grep -q 'full_vocab_pick_stage2' "$out/muse_run.metadata"

# The runtime shares K/V across two heads without rounding Q. Check the
# compensated dot2 candidates in the benchmark itself, not just the probe.
grep -q 'wave_attentionI6__halfLi2ELb0E' "$out/muse_run.metadata"
if grep -Eq 'wave_attentionI6__halfLi[24]ELb1E' "$out/muse_run.metadata"; then
    echo "unexpected benchmark-only paired query in muse_run" >&2
    exit 1
fi
for heads in 2 4; do
    awk -v name="wave_attentionI6__halfLi${heads}ELb1E" '
        />:/ {active = index($0, name)}
        active && $1 == "v_dot2_f32_f16" {found = 1}
        END {exit !found}' "$out/attention.isa"
done

for kernel in prepare_spec_samples reject_drafts matching_prefix dflash_selector_walk_kernel topk_topp_sample_stage2; do
    grep -q "$kernel" "$out/muse_run.metadata"
done

# Only the FP32 prefill schedule may run in the engine.
if grep -Eq 'prefill_attentionI.*ELb1EE' "$out/muse_run.metadata"; then
    echo "unexpected paired prefill in muse_run" >&2
    exit 1
fi
for tile in 4 8; do
    awk -v name="prefill_attentionI6__halfLi8ELi${tile}ELb1E" '
        />:/ {active = index($0, name)}
        active && $1 == "v_dot2_f32_f16" {found = 1}
        END {exit !found}' "$out/attention.isa"
done

# Global Q4 approximations must stay in the benchmark until accuracy clears.
if grep -q 'gqa_tile_attention_q4' "$out/muse_run.metadata"; then
    echo "unexpected approximate Q4 attention in muse_run" >&2
    exit 1
fi
for variant in 8_0 16_0 16_1; do
    op=v_dot2_f32_f16
    if [[ $variant == 16_1 ]]; then op=v_dot4_i32_i8; fi
    awk -v name="gqa_tile_attention_q4ILi${variant%_*}ELb${variant#*_}E" -v op="$op" '
        />:/ {active = index($0, name)}
        active && $1 == op {found = 1}
        END {exit !found}' "$out/kv_q4.isa"
done
