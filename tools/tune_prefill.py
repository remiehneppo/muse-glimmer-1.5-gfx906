"""Sequentially verify and benchmark available gfx906 grouped W4A8 prefill GEMM variants.

Supports two backends:
  - hip: compiles a temporary gfx906 HIP harness against this repo's src/ headers and sweeps
    available small_m_gemm and gemm_prefill<TileM, TileN, RegM, RegN, Rows, Aligned, FullM, WeightFirst>
    instantiations (plus gemm_ref and launch_projection as baselines).
  - muse-gemm: executes an existing build-native-hip/muse-gemm binary and summarizes its output.

Every candidate is verified bit-for-bit against gemm_ref with signaling-NaN guard bands and
a poisoned row beyond M before timing. The GPU stream runs one variant at a time sequentially.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
DEFAULT_MUSE_GEMM = REPO_ROOT / "build-native-hip" / "muse-gemm"

LAYER_OPS = ("qkvg", "o", "gate_up", "down")
ALL_SHAPES: dict[str, tuple[int, int]] = {
    "qkvg": (8704, 6656),
    "o": (6656, 4096),
    "gate_up": (39936, 6656),
    "down": (6656, 19968),
    "head": (202048, 6656),
}
K_PROJECTION_ROWS = 128
GFX906_LDS_TARGET_BYTES = 32768  # 32 KiB keeps 2 workgroups/CU inside 64 KiB LDS.


@dataclass(frozen=True)
class PrefillVariant:
    name: str
    tile_m: int
    tile_n: int
    reg_m: int
    reg_n: int
    min_m: int
    aligned_only: bool = False

    @property
    def threads(self) -> int:
        return (self.tile_m // self.reg_m) * (self.tile_n // self.reg_n)

    def lds_bytes(self, aligned: bool) -> int:
        # Matches src/gemm.hpp: constexpr unsigned padding = Aligned && TileM != 32 ? 0 : 4;
        padding = 0 if (aligned and self.tile_m != 32) else 4
        return 128 * (self.tile_m + self.tile_n + 2 * padding)


@dataclass(frozen=True)
class SmallMVariant:
    name: str
    tile_m: int
    use_lds: bool
    max_m: int = 17


SMALL_M_VARIANTS: tuple[SmallMVariant, ...] = (
    SmallMVariant("small_m2_cache", 2, False, 4),
    SmallMVariant("small_m2_lds", 2, True, 4),
    SmallMVariant("small_m4_cache", 4, False, 4),
    SmallMVariant("small_m4_lds", 4, True, 4),
    SmallMVariant("small_m8_cache", 8, False, 17),
    SmallMVariant("small_m8_lds", 8, True, 17),
    SmallMVariant("small_m16_cache", 16, False, 17),
    SmallMVariant("small_m16_lds", 16, True, 17),
)

# All variants satisfy src/gemm.hpp static_asserts and fit <= 32 KiB LDS/block on gfx906.
PREFILL_VARIANTS: tuple[PrefillVariant, ...] = (
    PrefillVariant("prefill_8x16_1x2", 8, 16, 1, 2, 5),
    PrefillVariant("prefill_8x32_2x2", 8, 32, 2, 2, 5),
    PrefillVariant("prefill_8x32_1x4", 8, 32, 1, 4, 5),
    PrefillVariant("prefill_8x64_2x4", 8, 64, 2, 4, 5),
    PrefillVariant("prefill_8x64_1x4", 8, 64, 1, 4, 5),
    PrefillVariant("prefill_16x16_2x2", 16, 16, 2, 2, 9),
    PrefillVariant("prefill_16x32_2x4", 16, 32, 2, 4, 9),
    PrefillVariant("prefill_16x32_2x2", 16, 32, 2, 2, 9),
    PrefillVariant("prefill_16x64_4x4", 16, 64, 4, 4, 8),
    PrefillVariant("prefill_16x64_2x4", 16, 64, 2, 4, 8),
    PrefillVariant("prefill_16x128_4x4", 16, 128, 4, 4, 16),
    PrefillVariant("prefill_16x128_2x8", 16, 128, 2, 8, 16),
    PrefillVariant("prefill_32x32_4x4", 32, 32, 4, 4, 12),
    PrefillVariant("prefill_32x32_2x4", 32, 32, 2, 4, 12),
    PrefillVariant("prefill_32x64_4x4", 32, 64, 4, 4, 12),
    PrefillVariant("prefill_32x64_2x4", 32, 64, 2, 4, 12),
    PrefillVariant("prefill_32x64_4x8", 32, 64, 4, 8, 12),
    PrefillVariant("prefill_32x128_4x4", 32, 128, 4, 4, 16),
    PrefillVariant("prefill_32x128_4x8", 32, 128, 4, 8, 16),
    PrefillVariant("prefill_64x32_4x4", 64, 32, 4, 4, 16),
    PrefillVariant("prefill_64x64_4x4", 64, 64, 4, 4, 16),
    PrefillVariant("prefill_64x64_4x8", 64, 64, 4, 8, 16),
    PrefillVariant("prefill_64x64_8x4", 64, 64, 8, 4, 16),
    PrefillVariant("prefill_64x128_4x8", 64, 128, 4, 8, 32),
    PrefillVariant("prefill_64x128_8x8", 64, 128, 8, 8, 32),
    PrefillVariant("prefill_128x64_8x4", 128, 64, 8, 4, 32),
    PrefillVariant("prefill_128x64_8x8", 128, 64, 8, 8, 32),
    # 128x128 only fits <= 32 KiB LDS when Aligned=true (padding=0 -> 32768 B).
    PrefillVariant("prefill_128x128_8x8", 128, 128, 8, 8, 64, aligned_only=True),
)


def validate_variant_table() -> None:
    """Assert that every registered template instantiation satisfies src/gemm.hpp constraints."""
    seen: set[str] = set()
    for s in SMALL_M_VARIANTS:
        if s.name in seen:
            raise ValueError(f"duplicate variant name: {s.name}")
        seen.add(s.name)
        if s.tile_m not in (2, 4, 8, 16):
            raise ValueError(f"{s.name}: invalid TileM {s.tile_m}")
    for v in PREFILL_VARIANTS:
        if v.name in seen:
            raise ValueError(f"duplicate variant name: {v.name}")
        seen.add(v.name)
        if v.tile_m % v.reg_m != 0 or v.tile_n % v.reg_n != 0:
            raise ValueError(f"{v.name}: tile not divisible by register tile")
        if v.reg_m not in (1, 2, 4, 8) or v.reg_n not in (2, 4, 8):
            raise ValueError(
                f"{v.name}: unsupported register tile ({v.reg_m}, {v.reg_n})"
            )
        if v.threads not in (64, 128, 256):
            raise ValueError(f"{v.name}: unsupported BlockThreads {v.threads}")
        if v.tile_n < 16 or (v.tile_n % 16) != 0 or (K_PROJECTION_ROWS % v.tile_n) != 0:
            raise ValueError(
                f"{v.name}: TileN {v.tile_n} does not divide {K_PROJECTION_ROWS}"
            )
        if v.aligned_only:
            if v.lds_bytes(aligned=True) > GFX906_LDS_TARGET_BYTES:
                raise ValueError(
                    f"{v.name}: aligned LDS exceeds {GFX906_LDS_TARGET_BYTES} B"
                )
        else:
            if v.lds_bytes(aligned=False) > GFX906_LDS_TARGET_BYTES:
                raise ValueError(
                    f"{v.name}: padded LDS exceeds {GFX906_LDS_TARGET_BYTES} B"
                )


def _emit_small_m_dispatch(rows_expr: str) -> str:
    lines: list[str] = []
    for s in SMALL_M_VARIANTS:
        lds = "true" if s.use_lds else "false"
        if s.tile_m <= 4:
            cond = f"d.m >= 2u && d.m <= {s.max_m}u"
        elif s.tile_m == 8:
            cond = f"d.m >= 5u && d.m <= {s.max_m}u"
        else:
            cond = f"d.m >= 9u && d.m <= {s.max_m}u"
        lines.append(
            f'    if (want("{s.name}") && {cond})\n'
            f'        run_small.template operator()<{s.tile_m}, {lds}, {rows_expr}>("{s.name}");'
        )
    return "\n".join(lines)


def _emit_prefill_dispatch(
    aligned: bool, full_m: bool, include_aligned_only: bool
) -> str:
    lines: list[str] = []
    rows_expr = "kProjectionRows" if aligned else "1"
    aligned_str = "true" if aligned else "false"
    full_m_str = "true" if full_m else "false"
    for v in PREFILL_VARIANTS:
        if v.aligned_only and not (aligned and include_aligned_only):
            continue
        suffix = "_fullm" if full_m else ("_aligned" if aligned else "")
        kname = f"{v.name}{suffix}"
        cond = f'want("{kname}") && d.m >= {v.min_m}u'
        if aligned:
            cond += (
                f" && (d.n % {v.tile_n}u == 0) && (kProjectionRows % {v.tile_n}u == 0)"
            )
        if full_m:
            cond += f" && (d.m % {v.tile_m}u == 0)"
        lines.append(
            f"    if ({cond})\n"
            f"        run_prefill.template operator()<{v.tile_m}, {v.tile_n}, {v.reg_m}, {v.reg_n}, "
            f'{rows_expr}, {aligned_str}, {full_m_str}>("{kname}");'
        )
    if aligned and full_m:
        lines.append(
            '    if (want("prefill_64x64_4x4_weight_first") && d.m % 64 == 0)\n'
            '        run_prefill.template operator()<64,64,4,4,kProjectionRows,true,true,true>'
            '("prefill_64x64_4x4_weight_first");'
        )
    return "\n".join(lines)


def generate_hip_harness() -> str:
    """Render a self-contained HIP source that benchmarks every variant sequentially."""
    small_rm = _emit_small_m_dispatch("1")
    small_pk = _emit_small_m_dispatch("kProjectionRows")
    prefill_rm = _emit_prefill_dispatch(
        aligned=False, full_m=False, include_aligned_only=False
    )
    prefill_pk = _emit_prefill_dispatch(
        aligned=True, full_m=False, include_aligned_only=True
    )
    prefill_pk_fullm = _emit_prefill_dispatch(
        aligned=True, full_m=True, include_aligned_only=True
    )

    return f"""\
#include "bench_stats.hpp"
#include "catalog.hpp"
#include "dispatch_gemm.hpp"
#include "gemm.hpp"
#include "hip_bench.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {{
using namespace muse;

constexpr unsigned kGuard = 64;
constexpr uint32_t kGuardBits = 0x7f812345u; // signaling NaN pattern

uint32_t next_u32(uint32_t &s) {{
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}}

struct KernelMeta {{
    const char *name;
    int regs;
    int shared;
    int local;
}};

template <class Fn> KernelMeta inspect_kernel(const char *name, Fn fn) {{
    hipFuncAttributes attr{{}};
    HIP(hipFuncGetAttributes(&attr, reinterpret_cast<const void *>(fn)));
    return KernelMeta{{name, attr.numRegs, int(attr.sharedSizeBytes), int(attr.localSizeBytes)}};
}}

struct BenchShape {{
    const char *op;
    unsigned n;
    unsigned k;
}};

constexpr BenchShape kAllShapes[] = {{
    {{"qkvg", 8704, 6656}},
    {{"o", 6656, 4096}},
    {{"gate_up", 39936, 6656}},
    {{"down", 6656, 19968}},
    {{"head", 202048, 6656}},
}};

const BenchShape &find_bench_shape(const std::string &op) {{
    for (const auto &s : kAllShapes)
        if (op == s.op)
            return s;
    throw std::invalid_argument("unknown op: " + op);
}}

struct MultiTokenData {{
    unsigned m, n, k;
    unsigned stride_a, stride_sums, stride_out;
    std::vector<uint32_t> codes;
    std::vector<Params> params;
    std::vector<int8_t> a;
    std::vector<int32_t> sums;
    std::vector<float> sx;
}};

MultiTokenData make_synthetic(unsigned m, unsigned n, unsigned k, unsigned pad_a,
                              unsigned pad_s, unsigned pad_o, uint32_t seed) {{
    MultiTokenData d{{}};
    d.m = m;
    d.n = n;
    d.k = k;
    unsigned groups = k / 256;
    d.stride_a = k + pad_a;
    d.stride_sums = groups + pad_s;
    d.stride_out = n + pad_o;

    uint32_t rng = seed ^ (n * 2654435761u) ^ (k * 40503u);
    d.codes.resize(size_t(n) * (k / 8));
    for (auto &w : d.codes)
        w = next_u32(rng);
    d.params.resize(size_t(n) * groups);
    for (size_t i = 0; i < d.params.size(); ++i) {{
        float sc = (i % 2 == 0) ? 0.03125f : 0.0625f;
        float of = (i % 3 == 0) ? -7.5f : ((i % 3 == 1) ? -8.0f : -7.25f);
        d.params[i] = Params{{_Float16(sc), _Float16(of)}};
    }}

    // Allocate +1 poisoned row beyond M to catch any OOB read on odd/partial M tiles.
    d.a.assign(size_t(m + 1) * d.stride_a, -128);
    d.sums.assign(size_t(m + 1) * d.stride_sums, 0x3fffffff);
    d.sx.assign(m + 1, std::numeric_limits<float>::quiet_NaN());

    for (unsigned tok = 0; tok < m; ++tok) {{
        int8_t *a_row = d.a.data() + size_t(tok) * d.stride_a;
        int32_t *s_row = d.sums.data() + size_t(tok) * d.stride_sums;
        if (tok % 4 == 0) {{
            std::fill(a_row, a_row + k, int8_t(0));
            d.sx[tok] = 0x1p-24f;
        }} else if (tok % 4 == 1) {{
            for (unsigned i = 0; i < k; ++i)
                a_row[i] = (i & 1) ? int8_t(127) : int8_t(-127);
            d.sx[tok] = 3.5f;
        }} else if (tok % 4 == 2) {{
            std::fill(a_row, a_row + k, int8_t(-127));
            d.sx[tok] = 0.0625f;
        }} else {{
            for (unsigned i = 0; i < k; ++i)
                a_row[i] = int8_t(int(next_u32(rng) % 255u) - 127);
            d.sx[tok] = float(_Float16(0.02f * float(1 + (tok % 13))));
        }}
        for (unsigned g = 0; g < groups; ++g) {{
            int32_t acc = 0;
            for (unsigned i = 0; i < 256; ++i)
                acc += a_row[g * 256 + i];
            s_row[g] = acc;
        }}
    }}
    return d;
}}

void verify_guards(const std::vector<float> &buf, unsigned m, unsigned n, unsigned stride_out) {{
    for (unsigned i = 0; i < kGuard; ++i) {{
        if (std::bit_cast<uint32_t>(buf[i]) != kGuardBits ||
            std::bit_cast<uint32_t>(buf[buf.size() - 1 - i]) != kGuardBits)
            throw std::runtime_error("guard band corrupted");
    }}
    for (unsigned tok = 0; tok < m; ++tok) {{
        for (unsigned col = n; col < stride_out; ++col) {{
            float v = buf[kGuard + size_t(tok) * stride_out + col];
            if (std::bit_cast<uint32_t>(v) != kGuardBits)
                throw std::runtime_error("stride padding corrupted");
        }}
    }}
}}

void verify_bit_exact(const std::vector<float> &ref, const std::vector<float> &got, unsigned m,
                      unsigned n, unsigned stride_out, const char *op, const char *label) {{
    for (unsigned tok = 0; tok < m; ++tok) {{
        for (unsigned row = 0; row < n; ++row) {{
            float r = ref[kGuard + size_t(tok) * stride_out + row];
            float g = got[kGuard + size_t(tok) * stride_out + row];
            if (!std::isfinite(g) || std::bit_cast<uint32_t>(r) != std::bit_cast<uint32_t>(g)) {{
                throw std::runtime_error(std::string(op) + " m=" + std::to_string(m) + " " +
                                         label + " mismatch at tok=" + std::to_string(tok) +
                                         " row=" + std::to_string(row) + " ref=" +
                                         std::to_string(r) + " got=" + std::to_string(g));
            }}
        }}
    }}
}}

template <class Launcher>
double measure_us(Launcher &&launch, hipStream_t stream, unsigned warmup, unsigned repeats,
                  double &p95_us) {{
    for (unsigned i = 0; i < warmup; ++i) {{
        launch();
        HIP(hipGetLastError());
    }}
    HIP(hipStreamSynchronize(stream));
    std::vector<double> samples;
    samples.reserve(repeats);
    Event start, stop;
    for (unsigned i = 0; i < repeats; ++i) {{
        HIP(hipEventRecord(start.handle, stream));
        launch();
        HIP(hipGetLastError());
        HIP(hipEventRecord(stop.handle, stream));
        HIP(hipEventSynchronize(stop.handle));
        float ms = 0.0f;
        HIP(hipEventElapsedTime(&ms, start.handle, stop.handle));
        samples.push_back(double(ms) * 1000.0);
    }}
    auto t = timing(samples);
    p95_us = t.p95;
    return t.p50;
}}

void emit_result(const char *op, const char *layout, const KernelMeta &meta, bool has_meta,
                 unsigned m, unsigned n, unsigned k, double p50, double p95, double ref_p50) {{
    double flops = 2.0 * double(m) * double(n) * double(k);
    double tops = flops / (p50 * 1e6);
    std::cout << std::fixed << std::setprecision(4)
              << "{{\\"op\\":" << json_string(op)
              << ",\\"mode\\":\\"grouped\\""
              << ",\\"layout\\":" << json_string(layout)
              << ",\\"kernel\\":" << json_string(meta.name)
              << ",\\"m\\":" << m << ",\\"n\\":" << n << ",\\"k\\":" << k
              << ",\\"verified\\":true"
              << ",\\"gpu_p50_us\\":" << p50
              << ",\\"gpu_p95_us\\":" << p95
              << ",\\"us_per_tok\\":" << (p50 / double(m))
              << ",\\"speedup_vs_ref\\":" << (ref_p50 / p50)
              << ",\\"tops\\":" << tops;
    if (has_meta) {{
        std::cout << ",\\"vgpr\\":" << meta.regs
                  << ",\\"lds\\":" << meta.shared
                  << ",\\"local\\":" << meta.local;
    }} else {{
        std::cout << ",\\"vgpr\\":null,\\"lds\\":null,\\"local\\":null";
    }}
    std::cout << "}}\\n";
    std::cout.flush();
}}

std::vector<std::string> split_csv(const std::string &s) {{
    std::vector<std::string> out;
    if (s.empty())
        return out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {{
        if (!item.empty())
            out.push_back(item);
    }}
    return out;
}}

struct Options {{
    std::vector<std::string> ops{{"qkvg", "o", "gate_up", "down"}};
    std::vector<unsigned> ms{{16u, 32u, 64u, 128u, 256u}};
    std::vector<std::string> variants;
    std::string layout = "repacked";
    bool include_full_m = false;
    bool skip_edge_check = false;
    unsigned warmup = 6;
    unsigned repeats = 40;
    uint32_t seed = 906;
}};

void upload_with_poison(const MultiTokenData &base, unsigned m, Buffer &d_a, Buffer &d_sums,
                        Buffer &d_sx, hipStream_t stream) {{
    HIP(hipMemcpyAsync(d_a.ptr, base.a.data(), size_t(m) * base.stride_a,
                       hipMemcpyHostToDevice, stream));
    HIP(hipMemcpyAsync(d_sums.ptr, base.sums.data(),
                       size_t(m) * base.stride_sums * sizeof(int32_t), hipMemcpyHostToDevice,
                       stream));
    HIP(hipMemcpyAsync(d_sx.ptr, base.sx.data(), size_t(m) * sizeof(float),
                       hipMemcpyHostToDevice, stream));
    std::vector<int8_t> poison_a(base.stride_a, -128);
    std::vector<int32_t> poison_s(base.stride_sums, 0x3fffffff);
    float poison_sx = std::numeric_limits<float>::quiet_NaN();
    HIP(hipMemcpyAsync(d_a.as<int8_t>() + size_t(m) * base.stride_a, poison_a.data(),
                       poison_a.size(), hipMemcpyHostToDevice, stream));
    HIP(hipMemcpyAsync(d_sums.as<int32_t>() + size_t(m) * base.stride_sums, poison_s.data(),
                       poison_s.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream));
    HIP(hipMemcpyAsync(d_sx.as<float>() + m, &poison_sx, sizeof(float), hipMemcpyHostToDevice,
                       stream));
}}

void run_variants_for_view(const char *op, const char *layout_name, bool use_repacked,
                           const MultiTokenData &d, const Buffer &d_codes_rm,
                           const Buffer &d_params_rm, const Buffer &d_codes_pk,
                           const Buffer &d_params_pk, const Buffer &d_a, const Buffer &d_sums,
                           const Buffer &d_sx, Buffer &d_out, hipStream_t stream,
                           const Options &opts, bool check_cpu) {{
    const unsigned groups = d.k / 256;
    const unsigned stride_a_words = d.stride_a / 4;
    const size_t out_elems = size_t(d.m) * d.stride_out + 2 * kGuard;
    std::vector<float> guard_init(out_elems, std::bit_cast<float>(kGuardBits));
    std::vector<float> ref_host(out_elems), cand_host(out_elems);

    auto want = [&](const std::string &name) -> bool {{
        if (opts.variants.empty())
            return true;
        return std::find(opts.variants.begin(), opts.variants.end(), name) != opts.variants.end();
    }};

    auto reset_out = [&]() {{
        HIP(hipMemcpyAsync(d_out.ptr, guard_init.data(), out_elems * sizeof(float),
                           hipMemcpyHostToDevice, stream));
    }};
    auto read_out = [&](std::vector<float> &dst) {{
        HIP(hipMemcpyAsync(dst.data(), d_out.ptr, out_elems * sizeof(float),
                           hipMemcpyDeviceToHost, stream));
        HIP(hipStreamSynchronize(stream));
        verify_guards(dst, d.m, d.n, d.stride_out);
    }};

    dim3 grid_ref((d.n + 3) / 4, d.m);
    auto launch_ref = [&]() {{
        hipLaunchKernelGGL(gemm_ref, grid_ref, dim3(128), 0, stream, d_codes_rm.as<uint32_t>(),
                           d_params_rm.as<Params>(), d_a.as<uint32_t>(), stride_a_words,
                           d_sums.as<int32_t>(), d.stride_sums, d_sx.as<float>(), d.m, d.n, groups,
                           d_out.as<float>() + kGuard, d.stride_out);
    }};

    reset_out();
    launch_ref();
    HIP(hipGetLastError());
    read_out(ref_host);

    if (check_cpu) {{
        std::vector<float> cpu_out(size_t(d.m) * d.stride_out, std::bit_cast<float>(kGuardBits));
        emulate_gemm(d.m, d.n, d.k, d.codes.data(), d.params.data(), d.a.data(), d.stride_a,
                     d.sums.data(), d.stride_sums, d.sx.data(), cpu_out.data(), d.stride_out);
        for (unsigned tok = 0; tok < d.m; ++tok) {{
            for (unsigned row = 0; row < d.n; ++row) {{
                float c = cpu_out[size_t(tok) * d.stride_out + row];
                float g = ref_host[kGuard + size_t(tok) * d.stride_out + row];
                if (!std::isfinite(g) || std::fabs(c - g) > 1e-4f * (1.0f + std::fabs(c)))
                    throw std::runtime_error(std::string(op) + " gemm_ref vs CPU mismatch");
            }}
        }}
    }}

    double ref_p95 = 0.0;
    double ref_p50 = measure_us(launch_ref, stream, opts.warmup, opts.repeats, ref_p95);
    if (!check_cpu)
        emit_result(op, "row_major", inspect_kernel("gemm_ref", gemm_ref), true, d.m, d.n, d.k,
                    ref_p50, ref_p95, ref_p50);

    const Buffer &w_codes = use_repacked ? d_codes_pk : d_codes_rm;
    const Buffer &w_params = use_repacked ? d_params_pk : d_params_rm;

    auto run_small = [&]<unsigned TileM, bool UseLds, unsigned Rows>(const char *kname) {{
        dim3 grid((d.n + 3) / 4, (d.m + TileM - 1) / TileM);
        auto launch = [&]() {{
            hipLaunchKernelGGL(HIP_KERNEL_NAME(small_m_gemm<TileM, UseLds, Rows>), grid, dim3(128),
                               0, stream, w_codes.as<uint32_t>(), w_params.as<Params>(),
                               d_a.as<uint32_t>(), stride_a_words, d_sums.as<int32_t>(),
                               d.stride_sums, d_sx.as<float>(), d.m, d.n, groups,
                               d_out.as<float>() + kGuard, d.stride_out);
        }};
        reset_out();
        launch();
        HIP(hipGetLastError());
        read_out(cand_host);
        verify_bit_exact(ref_host, cand_host, d.m, d.n, d.stride_out, op, kname);
        if (!check_cpu) {{
            double p95 = 0.0;
            double p50 = measure_us(launch, stream, opts.warmup, opts.repeats, p95);
            emit_result(op, layout_name,
                        inspect_kernel(kname, small_m_gemm<TileM, UseLds, Rows>), true, d.m, d.n,
                        d.k, p50, p95, ref_p50);
        }}
    }};

    auto run_prefill = [&]<unsigned TileM, unsigned TileN, unsigned RegM, unsigned RegN,
                           unsigned Rows, bool Aligned, bool FullM, bool WeightFirst = false>(const char *kname) {{
        constexpr unsigned BlockThreads = (TileM / RegM) * (TileN / RegN);
        dim3 grid((d.n + TileN - 1) / TileN, (d.m + TileM - 1) / TileM);
        if constexpr (WeightFirst) std::swap(grid.x, grid.y);
        auto launch = [&]() {{
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(gemm_prefill<TileM, TileN, RegM, RegN, Rows, Aligned, FullM, WeightFirst>), grid,
                dim3(BlockThreads), 0, stream, w_codes.as<uint32_t>(), w_params.as<Params>(),
                d_a.as<uint32_t>(), stride_a_words, d_sums.as<int32_t>(), d.stride_sums,
                d_sx.as<float>(), d.m, d.n, groups, d_out.as<float>() + kGuard, d.stride_out);
        }};
        reset_out();
        launch();
        HIP(hipGetLastError());
        read_out(cand_host);
        verify_bit_exact(ref_host, cand_host, d.m, d.n, d.stride_out, op, kname);
        if (!check_cpu) {{
            double p95 = 0.0;
            double p50 = measure_us(launch, stream, opts.warmup, opts.repeats, p95);
            emit_result(op, layout_name,
                        inspect_kernel(kname,
                                       gemm_prefill<TileM, TileN, RegM, RegN, Rows, Aligned, FullM, WeightFirst>),
                        true, d.m, d.n, d.k, p50, p95, ref_p50);
        }}
    }};

    if (!check_cpu && want("current_dispatch") && find_shape(1, d.n, d.k)) {{
        auto launch_disp = [&]() {{
            if (use_repacked) {{
                launch_projection<kProjectionRows>(
                    stream, d_codes_pk.as<uint32_t>(), d_params_pk.as<Params>(),
                    d_a.as<uint32_t>(), stride_a_words, d_sums.as<int32_t>(), d.stride_sums,
                    d_sx.as<float>(), d.m, d.n, d.k, d_out.as<float>() + kGuard, d.stride_out);
            }} else {{
                launch_projection<1>(
                    stream, d_codes_rm.as<uint32_t>(), d_params_rm.as<Params>(),
                    d_a.as<uint32_t>(), stride_a_words, d_sums.as<int32_t>(), d.stride_sums,
                    d_sx.as<float>(), d.m, d.n, d.k, d_out.as<float>() + kGuard, d.stride_out);
            }}
        }};
        reset_out();
        launch_disp();
        HIP(hipGetLastError());
        read_out(cand_host);
        verify_bit_exact(ref_host, cand_host, d.m, d.n, d.stride_out, op, "current_dispatch");
        double p95 = 0.0;
        double p50 = measure_us(launch_disp, stream, opts.warmup, opts.repeats, p95);
        KernelMeta dm{{"current_dispatch", -1, -1, -1}};
        emit_result(op, layout_name, dm, false, d.m, d.n, d.k, p50, p95, ref_p50);
    }}

    if (use_repacked) {{
        const bool a_aligned =
            (stride_a_words % 4) == 0 && reinterpret_cast<uintptr_t>(d_a.ptr) % alignof(uint4) == 0;
        if (!a_aligned)
            throw std::runtime_error("repacked aligned benchmark requires 16-byte aligned A");
{small_pk}
{prefill_pk}
        if (opts.include_full_m) {{
{prefill_pk_fullm}
        }}
    }} else {{
{small_rm}
{prefill_rm}
    }}
}}

void run_edge_check(const Options &opts) {{
    Stream stream;
    const unsigned n = 19, k = 512, pad_a = 32, pad_s = 3, pad_o = 7;
    const std::vector<unsigned> edge_ms{{1u, 2u, 15u, 16u, 17u}};
    unsigned max_m = 17u;
    auto base = make_synthetic(max_m, n, k, pad_a, pad_s, pad_o, opts.seed);
    Buffer d_codes_rm, d_params_rm, d_a, d_sums, d_sx, d_out;
    upload(d_codes_rm, base.codes, stream.handle);
    upload(d_params_rm, base.params, stream.handle);
    d_a.allocate(base.a.size());
    d_sums.allocate(base.sums.size() * sizeof(int32_t));
    d_sx.allocate(base.sx.size() * sizeof(float));
    d_out.allocate((size_t(max_m) * base.stride_out + 2 * kGuard) * sizeof(float));

    Options edge_opts = opts;
    edge_opts.variants.clear(); // verify every non-aligned variant on edge strides
    for (unsigned m : edge_ms) {{
        MultiTokenData view = base;
        view.m = m;
        upload_with_poison(base, m, d_a, d_sums, d_sx, stream.handle);
        run_variants_for_view("edge_stride", "row_major", false, view, d_codes_rm, d_params_rm,
                              d_codes_rm, d_params_rm, d_a, d_sums, d_sx, d_out, stream.handle,
                              edge_opts, true);
    }}
    std::cout << "{{\\"edge_check_ok\\":true}}\\n";
    std::cout.flush();
}}

void run_shape(const BenchShape &sh, const Options &opts) {{
    Stream stream;
    const unsigned max_m = *std::max_element(opts.ms.begin(), opts.ms.end());
    const bool use_repacked =
        (opts.layout == "repacked") && (sh.n % kProjectionRows == 0) && find_shape(1, sh.n, sh.k);
    const char *layout_name = use_repacked ? "repacked" : "row_major";

    auto base = make_synthetic(max_m, sh.n, sh.k, 0, 0, 0, opts.seed);
    Buffer d_codes_rm, d_params_rm, d_codes_pk, d_params_pk, d_a, d_sums, d_sx, d_out;
    upload(d_codes_rm, base.codes, stream.handle);
    upload(d_params_rm, base.params, stream.handle);
    if (use_repacked) {{
        Buffer d_repack_tmp;
        d_repack_tmp.allocate(kRepackBytes);
        upload(d_codes_pk, base.codes, stream.handle);
        upload(d_params_pk, base.params, stream.handle);
        repack_projection(stream.handle, d_codes_pk.ptr, d_params_pk.ptr, sh.n, sh.k,
                          d_repack_tmp.ptr);
        HIP(hipStreamSynchronize(stream.handle));
    }}
    d_a.allocate(base.a.size());
    d_sums.allocate(base.sums.size() * sizeof(int32_t));
    d_sx.allocate(base.sx.size() * sizeof(float));
    d_out.allocate((size_t(max_m) * base.stride_out + 2 * kGuard) * sizeof(float));

    for (unsigned m : opts.ms) {{
        MultiTokenData view = base;
        view.m = m;
        upload_with_poison(base, m, d_a, d_sums, d_sx, stream.handle);
        run_variants_for_view(sh.op, layout_name, use_repacked, view, d_codes_rm, d_params_rm,
                              use_repacked ? d_codes_pk : d_codes_rm,
                              use_repacked ? d_params_pk : d_params_rm, d_a, d_sums, d_sx, d_out,
                              stream.handle, opts, false);
    }}
}}
}} // namespace

int main(int argc, char **argv) {{
    try {{
        Options opts;
        for (int i = 1; i < argc; ++i) {{
            std::string arg = argv[i];
            auto need = [&](const char *flag) -> std::string {{
                if (i + 1 >= argc)
                    throw std::invalid_argument(std::string("missing value for ") + flag);
                return argv[++i];
            }};
            if (arg == "--ops") {{
                opts.ops = split_csv(need("--ops"));
            }} else if (arg == "--ms") {{
                opts.ms.clear();
                for (const auto &tok : split_csv(need("--ms"))) {{
                    unsigned val = unsigned(std::stoul(tok));
                    if (val == 0)
                        throw std::invalid_argument("m must be >= 1");
                    opts.ms.push_back(val);
                }}
            }} else if (arg == "--variants") {{
                opts.variants = split_csv(need("--variants"));
            }} else if (arg == "--layout") {{
                opts.layout = need("--layout");
                if (opts.layout != "repacked" && opts.layout != "row_major")
                    throw std::invalid_argument("layout must be repacked or row_major");
            }} else if (arg == "--include-full-m") {{
                opts.include_full_m = true;
            }} else if (arg == "--skip-edge-check") {{
                opts.skip_edge_check = true;
            }} else if (arg == "--warmup") {{
                opts.warmup = unsigned(std::stoul(need("--warmup")));
            }} else if (arg == "--repeats") {{
                opts.repeats = unsigned(std::stoul(need("--repeats")));
                if (opts.repeats == 0)
                    throw std::invalid_argument("repeats must be >= 1");
            }} else if (arg == "--seed") {{
                opts.seed = uint32_t(std::stoul(need("--seed")));
            }} else {{
                throw std::invalid_argument("unknown argument: " + arg);
            }}
        }}
        if (opts.ops.empty() || opts.ms.empty())
            throw std::invalid_argument("--ops and --ms must be non-empty");

        require_mi50();
        if (!opts.skip_edge_check)
            run_edge_check(opts);
        for (const auto &op : opts.ops)
            run_shape(find_bench_shape(op), opts);
        return 0;
    }} catch (const std::exception &e) {{
        std::cerr << "tune_prefill error: " << e.what() << '\\n';
        return 1;
    }}
}}
"""


def parse_csv_arg(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_ms_arg(raw: str) -> list[int]:
    ms = [int(item) for item in parse_csv_arg(raw)]
    if not ms or any(m < 1 for m in ms):
        raise ValueError("--ms must contain positive integers")
    return ms


def parse_jsonl_stream(
    stdout_text: str, default_verified: bool
) -> tuple[list[dict[str, Any]], bool]:
    records: list[dict[str, Any]] = []
    edge_ok = False
    for raw_line in stdout_text.splitlines():
        line = raw_line.strip()
        if not line.startswith("{"):
            continue
        obj = json.loads(line)
        if obj.get("edge_check_ok") is True:
            edge_ok = True
            continue
        if "kernel" in obj and "gpu_p50_us" in obj:
            obj.setdefault("verified", default_verified)
            records.append(obj)
    return records, edge_ok


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    prod = [r for r in records if r.get("op") in ALL_SHAPES]
    by_op_m: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for r in prod:
        key = (str(r["op"]), int(r["m"]))
        by_op_m.setdefault(key, []).append(r)

    per_op_m: list[dict[str, Any]] = []
    best_zero_spill_lookup: dict[tuple[str, int], dict[str, Any]] = {}
    ref_lookup: dict[tuple[str, int], float] = {}
    disp_lookup: dict[tuple[str, int], dict[str, Any]] = {}

    for (op, m), rows in sorted(
        by_op_m.items(), key=lambda item: (item[0][1], item[0][0])
    ):
        verified_rows = [r for r in rows if r.get("verified")]
        if not verified_rows:
            continue
        ref_row = next((r for r in verified_rows if r["kernel"] == "gemm_ref"), None)
        disp_row = next(
            (r for r in verified_rows if r["kernel"] == "current_dispatch"), None
        )
        if ref_row is not None:
            ref_lookup[(op, m)] = float(ref_row["gpu_p50_us"])
        if disp_row is not None:
            disp_lookup[(op, m)] = disp_row

        best_overall = min(verified_rows, key=lambda r: float(r["gpu_p50_us"]))
        zero_spill_rows = [r for r in verified_rows if r.get("local") == 0]
        best_zs = (
            min(zero_spill_rows, key=lambda r: float(r["gpu_p50_us"]))
            if zero_spill_rows
            else None
        )
        if best_zs is not None:
            best_zero_spill_lookup[(op, m)] = best_zs

        chosen = best_zs or best_overall
        ref_p50 = float(ref_row["gpu_p50_us"]) if ref_row else None
        disp_p50 = float(disp_row["gpu_p50_us"]) if disp_row else None
        chosen_p50 = float(chosen["gpu_p50_us"])

        per_op_m.append(
            {
                "op": op,
                "m": m,
                "n": int(chosen["n"]),
                "k": int(chosen["k"]),
                "layout": chosen.get("layout", "row_major"),
                "candidates_tested": len(verified_rows),
                "best_kernel": chosen["kernel"],
                "best_p50_us": chosen_p50,
                "best_p95_us": float(chosen["gpu_p95_us"]),
                "best_tops": float(chosen["tops"]),
                "best_vgpr": chosen.get("vgpr"),
                "best_lds": chosen.get("lds"),
                "best_local": chosen.get("local"),
                "best_overall_kernel": best_overall["kernel"],
                "best_overall_p50_us": float(best_overall["gpu_p50_us"]),
                "best_overall_local": best_overall.get("local"),
                "ref_p50_us": ref_p50,
                "current_dispatch_p50_us": disp_p50,
                "speedup_vs_ref": (ref_p50 / chosen_p50) if ref_p50 else None,
                "speedup_vs_dispatch": (disp_p50 / chosen_p50) if disp_p50 else None,
            }
        )

    # Aggregate 4 transformer layer projections per M (52 layers total in Muse Glimmer).
    ms_present = sorted({m for _, m in by_op_m})
    per_m_layer: list[dict[str, Any]] = []
    for m in ms_present:
        if not all((op, m) in by_op_m for op in LAYER_OPS):
            continue
        kernel_totals: dict[str, float] = {}
        kernel_max_local: dict[str, int] = {}
        all_kernels = set.intersection(
            *(
                {r["kernel"] for r in by_op_m[(op, m)] if r.get("verified")}
                for op in LAYER_OPS
            )
        )
        for kname in sorted(all_kernels):
            op_rows = [
                next(
                    r
                    for r in by_op_m[(op, m)]
                    if r["kernel"] == kname and r.get("verified")
                )
                for op in LAYER_OPS
            ]
            kernel_totals[kname] = sum(float(r["gpu_p50_us"]) for r in op_rows)
            if all(r.get("local") is not None for r in op_rows):
                kernel_max_local[kname] = max(int(r["local"]) for r in op_rows)

        zero_spill_totals = {
            k: v for k, v in kernel_totals.items() if kernel_max_local.get(k, -1) == 0
        }
        best_single_name = None
        best_single_us = None
        if zero_spill_totals:
            best_single_name = min(zero_spill_totals, key=zero_spill_totals.get)
            best_single_us = zero_spill_totals[best_single_name]
        elif kernel_totals:
            best_single_name = min(kernel_totals, key=kernel_totals.get)
            best_single_us = kernel_totals[best_single_name]

        mix_ready = all((op, m) in best_zero_spill_lookup for op in LAYER_OPS)
        mix_us = (
            sum(
                float(best_zero_spill_lookup[(op, m)]["gpu_p50_us"]) for op in LAYER_OPS
            )
            if mix_ready
            else None
        )
        mix_kernels = (
            {op: best_zero_spill_lookup[(op, m)]["kernel"] for op in LAYER_OPS}
            if mix_ready
            else None
        )

        ref_layer_us = kernel_totals.get("gemm_ref")
        disp_layer_us = kernel_totals.get("current_dispatch")

        def to_52_ms(layer_us: float | None) -> float | None:
            return (52.0 * layer_us / 1000.0) if layer_us is not None else None

        def to_gemm_tok_s(layer_us: float | None, m=m) -> float | None:
            ms52 = to_52_ms(layer_us)
            return (m * 1000.0 / ms52) if ms52 else None

        per_m_layer.append(
            {
                "m": m,
                "best_single_kernel": best_single_name,
                "best_single_layer_us": best_single_us,
                "best_single_52l_ms": to_52_ms(best_single_us),
                "best_single_gemm_tok_s": to_gemm_tok_s(best_single_us),
                "best_per_op_kernels": mix_kernels,
                "best_per_op_layer_us": mix_us,
                "best_per_op_52l_ms": to_52_ms(mix_us),
                "best_per_op_gemm_tok_s": to_gemm_tok_s(mix_us),
                "ref_layer_us": ref_layer_us,
                "current_dispatch_layer_us": disp_layer_us,
                "current_dispatch_52l_ms": to_52_ms(disp_layer_us),
                "mix_speedup_vs_ref": (ref_layer_us / mix_us)
                if (ref_layer_us and mix_us)
                else None,
                "mix_speedup_vs_dispatch": (
                    (disp_layer_us / mix_us) if (disp_layer_us and mix_us) else None
                ),
            }
        )

    return {
        "per_op_m": per_op_m,
        "per_m_layer": per_m_layer,
    }


def _fmt_opt(val: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    return f"{val:{fmt}}{suffix}" if val is not None else "-"


def print_summary(
    summary: dict[str, Any], backend: str, layout: str, edge_ok: bool
) -> None:
    print(
        f"\nPrefill GEMM Tuning Summary (backend={backend}, layout={layout}, edge_check={edge_ok})"
    )
    print("=" * 116)
    print(
        f"{'op':8} {'m':>4} {'best_zero_spill':28} {'p50_us':>10} {'p95_us':>10} "
        f"{'TOPS':>7} {'vgpr':>5} {'lds':>6} {'loc':>4} {'vs_ref':>7} {'vs_disp':>8}"
    )
    print("-" * 116)
    for row in summary["per_op_m"]:
        vgpr = str(row["best_vgpr"]) if row["best_vgpr"] is not None else "-"
        lds = str(row["best_lds"]) if row["best_lds"] is not None else "-"
        loc = str(row["best_local"]) if row["best_local"] is not None else "-"
        print(
            f"{row['op']:8} {row['m']:>4} {row['best_kernel']:28} "
            f"{row['best_p50_us']:>10.2f} {row['best_p95_us']:>10.2f} "
            f"{row['best_tops']:>7.2f} {vgpr:>5} {lds:>6} {loc:>4} "
            f"{_fmt_opt(row['speedup_vs_ref'], '.2f', 'x'):>7} "
            f"{_fmt_opt(row['speedup_vs_dispatch'], '.2f', 'x'):>8}"
        )
        if row["best_overall_kernel"] != row["best_kernel"]:
            print(
                f"         note: faster variant outside zero-spill set {row['best_overall_kernel']} "
                f"({row['best_overall_p50_us']:.2f} us, local={row['best_overall_local']})"
            )

    if summary["per_m_layer"]:
        print("\n52-Layer Projection Aggregate (qkvg + o + gate_up + down; GEMM only)")
        print("=" * 116)
        print(
            f"{'m':>4} {'best_single_kernel':28} {'52l_ms':>9} {'mix_52l_ms':>11} "
            f"{'mix_tok/s':>10} {'disp_52l_ms':>12} {'vs_ref':>7} {'vs_disp':>8}"
        )
        print("-" * 116)
        for item in summary["per_m_layer"]:
            print(
                f"{item['m']:>4} {item['best_single_kernel'] or '-'!s:28} "
                f"{_fmt_opt(item['best_single_52l_ms'], '.2f'):>9} "
                f"{_fmt_opt(item['best_per_op_52l_ms'], '.2f'):>11} "
                f"{_fmt_opt(item['best_per_op_gemm_tok_s'], '.1f'):>10} "
                f"{_fmt_opt(item['current_dispatch_52l_ms'], '.2f'):>12} "
                f"{_fmt_opt(item['mix_speedup_vs_ref'], '.2f', 'x'):>7} "
                f"{_fmt_opt(item['mix_speedup_vs_dispatch'], '.2f', 'x'):>8}"
            )
            if item["best_per_op_kernels"]:
                picks = ", ".join(
                    f"{op}={k}" for op, k in item["best_per_op_kernels"].items()
                )
                print(f"     best per-op: {picks}")


def print_variant_catalog(layout: str, include_full_m: bool) -> None:
    aligned = layout == "repacked"
    print(
        f"Registered gfx906 GEMM variants (layout={layout}, include_full_m={include_full_m}):"
    )
    print("  baselines: gemm_ref, current_dispatch")
    print("  small_m:")
    for s in SMALL_M_VARIANTS:
        print(
            f"    - {s.name:24} TileM={s.tile_m:<2} UseLds={s.use_lds!s:<5} max_m={s.max_m}"
        )
    print("  gemm_prefill:")
    for v in PREFILL_VARIANTS:
        if v.aligned_only and not aligned:
            continue
        suffix = "_aligned" if aligned else ""
        lds = v.lds_bytes(aligned=aligned)
        print(
            f"    - {v.name + suffix:30} Tile={v.tile_m}x{v.tile_n:<3} Reg={v.reg_m}x{v.reg_n} "
            f"Threads={v.threads:<3} LDS={lds:<5}B min_m={v.min_m}"
        )
        if aligned and include_full_m:
            print(
                f"    - {v.name + '_fullm':30} Tile={v.tile_m}x{v.tile_n:<3} Reg={v.reg_m}x{v.reg_n} "
                f"Threads={v.threads:<3} LDS={lds:<5}B min_m={v.min_m} (m % {v.tile_m} == 0)"
            )
    if aligned and include_full_m:
        print("    - prefill_64x64_4x4_weight_first  Full 64x64 tiles, M-major grid")


def clean_gpu_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("HSA_OVERRIDE_GFX_VERSION", None)
    return env


def run_muse_gemm_backend(
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], bool]:
    binary = args.muse_gemm
    if not binary.is_file():
        raise FileNotFoundError(f"muse-gemm binary not found: {binary}")
    cmd = [str(binary)]
    if args.full:
        cmd.append("--full")
    if not args.quiet:
        print(f"[run] {' '.join(cmd)}", file=sys.stderr, flush=True)
    proc = subprocess.run(
        cmd, env=clean_gpu_env(), capture_output=True, text=True, check=False
    )
    if proc.stderr and not args.quiet:
        print(proc.stderr, end="", file=sys.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"muse-gemm failed with exit code {proc.returncode}")
    records, _ = parse_jsonl_stream(proc.stdout, default_verified=True)
    # muse-gemm runs edge_stride vs CPU first and throws on any mismatch.
    return records, True


def run_hip_backend(
    args: argparse.Namespace, hipcc: str
) -> tuple[list[dict[str, Any]], bool]:
    def _build_and_run(work_dir: Path) -> tuple[list[dict[str, Any]], bool]:
        work_dir.mkdir(parents=True, exist_ok=True)
        src_path = work_dir / "tune_prefill_harness.hip.cpp"
        bin_path = work_dir / "tune_prefill_harness"
        src_path.write_text(generate_hip_harness(), encoding="utf-8")

        compile_cmd = [
            hipcc,
            "--offload-arch=gfx906",
            "-std=c++20",
            "-O3",
            "-Wall",
            "-Wextra",
            "-ffp-contract=off",
            "-I",
            str(SRC_DIR),
            str(src_path),
            "-o",
            str(bin_path),
        ]
        if not args.quiet:
            print(f"[build] {' '.join(compile_cmd)}", file=sys.stderr, flush=True)
        cproc = subprocess.run(
            compile_cmd,
            env=clean_gpu_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        if cproc.returncode != 0:
            sys.stderr.write(cproc.stderr)
            raise RuntimeError(f"hipcc failed with exit code {cproc.returncode}")

        run_cmd = [
            str(bin_path),
            "--ops",
            ",".join(args.ops),
            "--ms",
            ",".join(str(m) for m in args.ms),
            "--layout",
            args.layout,
            "--warmup",
            str(args.warmup),
            "--repeats",
            str(args.repeats),
            "--seed",
            str(args.seed),
        ]
        if args.variants:
            run_cmd.extend(["--variants", ",".join(args.variants)])
        if args.include_full_m:
            run_cmd.append("--include-full-m")
        if args.skip_edge_check:
            run_cmd.append("--skip-edge-check")

        if not args.quiet:
            print(f"[run] {' '.join(run_cmd)}", file=sys.stderr, flush=True)
        rproc = subprocess.run(
            run_cmd, env=clean_gpu_env(), capture_output=True, text=True, check=False
        )
        if rproc.stderr and not args.quiet:
            print(rproc.stderr, end="", file=sys.stderr)
        if rproc.returncode != 0:
            raise RuntimeError(f"harness failed with exit code {rproc.returncode}")
        return parse_jsonl_stream(rproc.stdout, default_verified=False)

    if args.keep_build is not None:
        return _build_and_run(args.keep_build)
    with tempfile.TemporaryDirectory(prefix="mi_kernel_tune_prefill_") as tmp:
        return _build_and_run(Path(tmp))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=("auto", "hip", "muse-gemm"),
        default="auto",
        help="Execution backend (default: auto prefers hipcc, falls back to build-native-hip/muse-gemm).",
    )
    parser.add_argument("--hipcc", default=None, help="Path to hipcc compiler.")
    parser.add_argument("--muse-gemm", type=Path, default=DEFAULT_MUSE_GEMM)
    parser.add_argument(
        "--layout",
        choices=("repacked", "row_major"),
        default="repacked",
        help="Weight layout for hip backend (default: repacked Rows=128 matching MuseEngine).",
    )
    parser.add_argument(
        "--ops",
        default=",".join(LAYER_OPS),
        help="Comma-separated ops to benchmark (qkvg,o,gate_up,down,head).",
    )
    parser.add_argument(
        "--ms",
        default="16,32,64,128,256",
        help="Comma-separated token batch sizes M to benchmark.",
    )
    parser.add_argument(
        "--variants",
        default="",
        help="Optional comma-separated kernel variant names to filter.",
    )
    parser.add_argument(
        "--include-full-m",
        action="store_true",
        help="Also sweep FullM=true instantiations on repacked layout when M %% TileM == 0.",
    )
    parser.add_argument(
        "--skip-edge-check",
        action="store_true",
        help="Skip edge_stride CPU emulate_gemm check (per-variant bit-exact check stays on).",
    )
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--seed", type=int, default=906)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Pass --full when running the muse-gemm backend.",
    )
    parser.add_argument("--keep-build", type=Path, default=None)
    parser.add_argument(
        "--output", type=Path, default=None, help="Write JSON report to this path."
    )
    parser.add_argument(
        "--list-variants",
        action="store_true",
        help="Validate and print available variants without compiling or touching a GPU.",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    validate_variant_table()
    parser = build_parser()
    args = parser.parse_args(argv)

    args.ops = parse_csv_arg(args.ops)
    for op in args.ops:
        if op not in ALL_SHAPES:
            parser.error(f"unknown op '{op}' (expected one of {', '.join(ALL_SHAPES)})")
    try:
        args.ms = parse_ms_arg(args.ms)
    except ValueError as exc:
        parser.error(str(exc))
    args.variants = parse_csv_arg(args.variants)
    if args.warmup < 0 or args.repeats < 1:
        parser.error("--warmup must be >= 0 and --repeats must be >= 1")

    if args.list_variants:
        print_variant_catalog(args.layout, args.include_full_m)
        return 0

    hipcc = args.hipcc or shutil.which("hipcc")
    backend = args.backend
    if backend == "auto":
        if hipcc:
            backend = "hip"
        elif args.muse_gemm.is_file():
            backend = "muse-gemm"
        else:
            parser.error("neither hipcc nor build-native-hip/muse-gemm is available")

    try:
        if backend == "hip":
            if not hipcc:
                raise FileNotFoundError(
                    "hipcc not found; pass --hipcc or --backend muse-gemm"
                )
            records, edge_ok = run_hip_backend(args, hipcc)
        else:
            records, edge_ok = run_muse_gemm_backend(args)
    except (OSError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if not records:
        print("error: benchmark produced no verified kernel records", file=sys.stderr)
        return 1

    actual_layout = "row_major" if backend == "muse-gemm" else args.layout
    summary = summarize_records(records)
    print_summary(summary, backend=backend, layout=actual_layout, edge_ok=edge_ok)

    if args.output is not None:
        report = {
            "backend": backend,
            "layout": actual_layout,
            "ops": args.ops,
            "ms": args.ms,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "seed": args.seed,
            "edge_check_ok": edge_ok,
            "variants_catalog": [asdict(v) for v in PREFILL_VARIANTS],
            "summary": summary,
            "records": records,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if not args.quiet:
            print(f"[saved] {args.output}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
