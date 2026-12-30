#pragma once
#include "plan.hpp"
#include <array>
#include <bit>
#include <cstdint>
#include <stdexcept>
#include <string_view>

#ifdef __HIPCC__
#include "device.hpp"
#endif

namespace muse {

// --- Unpacked W4 nibble container & bit-manipulation ---
struct alignas(8) Codes8 {
    uint32_t lo, hi;
};
static_assert(sizeof(Codes8) == 8);

#ifdef __HIP__
__host__ __device__
#endif
inline Codes8 unpack_word(uint32_t word) {
    constexpr uint32_t mask = 0x0f0f0f0f;
    return {word & mask, (word >> 4) & mask};
}

// Input starts on a 16-byte boundary. Each row holds 32 words per W4 group.
template <unsigned Width>
#ifdef __HIP__
__host__ __device__
#endif
inline void unpack_tile(const uint32_t *src, Codes8 *dst, unsigned words, unsigned thread) {
    static_assert(Width == 1 || Width == 2 || Width == 4);
    unsigned first = thread * Width;
    if (first >= words)
        return;
    if (first + Width <= words) {
        uint32_t tile[Width];
        __builtin_memcpy(tile, __builtin_assume_aligned(src + first, sizeof(tile)), sizeof(tile));
        for (unsigned i = 0; i < Width; ++i)
            dst[first + i] = unpack_word(tile[i]);
    } else {
        for (unsigned i = 0; first + i < words; ++i)
            dst[first + i] = unpack_word(src[first + i]);
    }
}

// --- W4A8 group dot primitives ---
// Independent scalar check in column order, before offset and scale.
inline int32_t reference_dot(const uint32_t *words, const int8_t *a) {
    int32_t total = 0;
    for (unsigned i = 0; i < 256; ++i) {
        unsigned shift = (i % 4) * 8 + ((i / 4) % 2) * 4;
        int q = (words[i / 8] >> shift) & 15;
        total += q * a[i];
    }
    return total;
}

#ifdef __HIP__
__host__ __device__
#endif
inline int32_t lane_dot(uint32_t word, uint32_t a0, uint32_t a1) {
    auto [low, high] = unpack_word(word);
#ifdef __HIP_DEVICE_COMPILE__
    int dot = __builtin_amdgcn_sdot4(a0, low, 0, false);
    return __builtin_amdgcn_sdot4(a1, high, dot, false);
#else
    int32_t dot = 0;
    for (int b = 0; b < 32; b += 8) {
        dot += int8_t(a0 >> b) * int8_t(low >> b);
        dot += int8_t(a1 >> b) * int8_t(high >> b);
    }
    return dot;
#endif
}

template <unsigned Lanes>
#ifdef __HIP__
__host__ __device__
#endif
inline int32_t packed_dot(const uint32_t *codes, const uint32_t *a) {
    static_assert(Lanes == 8 || Lanes == 16 || Lanes == 32 || Lanes == 64);
    constexpr unsigned width = Lanes < 32 ? 32 / Lanes : 1;
    uint32_t words[width];
    __builtin_memcpy(words, __builtin_assume_aligned(codes, sizeof(words)), sizeof(words));
    int32_t dot = 0;
    for (unsigned j = 0; j < width; ++j)
        dot += lane_dot(words[j], a[2 * j], a[2 * j + 1]);
    return dot;
}

// --- W4 group metadata & tile layout ---
struct Params {
    _Float16 scale, offset;
};
static_assert(sizeof(Params) == 4 && std::endian::native == std::endian::little);

// On disk, each row owns consecutive 256-element groups. In VRAM a wave
// reading the same group of adjacent rows fetches adjacent bytes.
constexpr unsigned kProjectionRows = 128;
constexpr unsigned kPaddedVocab =
    (vocab + kProjectionRows - 1) / kProjectionRows * kProjectionRows;
static_assert(vocab % 64 == 0); // All output tiles divide 64, even for the last half-panel.

template <unsigned Rows>
#if defined(__HIP__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr unsigned weight_group(unsigned row, unsigned groups, unsigned g) {
    return row / Rows * (Rows * groups) + g * Rows + row % Rows;
}

// --- Target projection shape catalog ---
struct Shape {
    std::string_view op;
    unsigned n, k;
};
constexpr std::array shapes{
    Shape{"qkvg", 8704, 6656}, Shape{"o", 6656, 4096}, Shape{"gate_up", 39936, 6656},
    Shape{"down", 6656, 19968}, Shape{"head", 202048, 6656},
};

constexpr const Shape *find_shape(unsigned n, unsigned k) {
    for (const auto &s : shapes)
        if (s.n == n && s.k == k)
            return &s;
    return nullptr;
}

#ifdef __HIPCC__

// Repack a chunk of kProjectionRows (128-row) tiles from row-major [rows, groups]
// to tile-interleaved weight_group<kProjectionRows>(row, groups, g).
constexpr size_t kRepackBytes = 16u << 20;

__global__ __launch_bounds__(256) void repack_w4_tiles(const uint4 *__restrict__ codes,
                                                       const Params *__restrict__ params,
                                                       uint4 *__restrict__ packed_codes,
                                                       Params *__restrict__ packed_params,
                                                       unsigned groups) {
    // Eight 16-byte loads per 256-weight group. Each block owns 32 groups.
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned i = t / 8u;
    unsigned j = weight_group<kProjectionRows>(i / groups, groups, i % groups);
    packed_codes[j * 8u + (t & 7u)] = codes[t];
    if ((t & 7u) == 0u)
        packed_params[j] = params[i];
}

// Shared in-place W4 tile repacker for both Target W4A8 and DFlash-2 W4A16 matrices.
inline hipError_t repack_w4_projection(hipStream_t stream, void *codes, void *params, unsigned n,
                                       unsigned k, void *scratch,
                                       size_t scratch_bytes = kRepackBytes) {
    if (n == 0u || k == 0u || (n % kProjectionRows) != 0u || (k % 256u) != 0u)
        return hipErrorInvalidValue;
    const unsigned groups = k / 256u;
    const unsigned total_tiles = n / kProjectionRows;
    const size_t tile_code_bytes = size_t(kProjectionRows) * groups * 128u;
    const size_t tile_param_bytes = size_t(kProjectionRows) * groups * sizeof(Params);
    const size_t tile_total_bytes = ((tile_code_bytes + 255u) & ~size_t(255u)) +
                                    ((tile_param_bytes + 255u) & ~size_t(255u));
    const unsigned max_tiles = unsigned(scratch_bytes / tile_total_bytes);
    if (max_tiles == 0u)
        return hipErrorInvalidValue;
    const size_t code_buf_aligned =
        (size_t(max_tiles) * tile_code_bytes + 255u) & ~size_t(255u);
    auto *tmp_codes = static_cast<uint8_t *>(scratch);
    auto *tmp_params = reinterpret_cast<Params *>(tmp_codes + code_buf_aligned);
    auto *c_base = static_cast<uint32_t *>(codes);
    auto *p_base = static_cast<Params *>(params);

    for (unsigned t0 = 0; t0 < total_tiles; t0 += max_tiles) {
        const unsigned cnt = (total_tiles - t0 < max_tiles) ? (total_tiles - t0) : max_tiles;
        const size_t grp_off = size_t(t0) * kProjectionRows * groups;
        uint32_t *c_ptr = c_base + grp_off * 32u;
        Params *p_ptr = p_base + grp_off;
        const unsigned blocks = (cnt * kProjectionRows * groups) / 32u;
        hipLaunchKernelGGL(repack_w4_tiles, dim3(blocks), dim3(256), 0, stream,
                           reinterpret_cast<const uint4 *>(c_ptr), p_ptr,
                           reinterpret_cast<uint4 *>(tmp_codes), tmp_params, groups);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess)
            return err;
        err = hipMemcpyAsync(c_ptr, tmp_codes, size_t(cnt) * tile_code_bytes,
                             hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess)
            return err;
        err = hipMemcpyAsync(p_ptr, tmp_params, size_t(cnt) * tile_param_bytes,
                             hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess)
            return err;
    }
    return hipSuccess;
}

inline void repack_projection(hipStream_t stream, void *codes, void *params, unsigned n, unsigned k,
                              void *scratch) {
    if ((n % kProjectionRows) != 0u || !find_shape(n == kPaddedVocab ? vocab : n, k))
        throw std::invalid_argument("unsupported projection layout");
    HIP(repack_w4_projection(stream, codes, params, n, k, scratch, kRepackBytes));
}

#endif // __HIPCC__

} // namespace muse
