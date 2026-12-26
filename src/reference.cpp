// Optional CPU acceleration for tools.reference (Grouped W4A8 only, ADR-0001).
#include <algorithm>
#include <cstdint>
#include <vector>

extern "C" void muse_project_v2(int m, int n, int k, int mode, const uint8_t *packed,
                                const float *scale, const float *offset, const int8_t *a,
                                const float *sx, const int32_t *sums, float *out) {
    (void)mode;
    const int groups = k / 256;
#pragma omp parallel
    {
        std::vector<float> acc(m);
#pragma omp for schedule(static)
        for (int row = 0; row < n; ++row) {
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (int g = 0; g < groups; ++g) {
                const int idx = row * groups + g;
                const auto *bytes = packed + idx * 128;
                const float s = scale[idx], o = offset[idx];
                alignas(64) int8_t codes[256];
                for (int i = 0; i < 128; ++i) {
                    codes[2 * i] = bytes[i] & 15;
                    codes[2 * i + 1] = bytes[i] >> 4;
                }
                for (int t = 0; t < m; ++t) {
                    const auto *x = a + t * k + g * 256;
                    int32_t dot = 0;
#pragma omp simd reduction(+ : dot)
                    for (int j = 0; j < 256; ++j)
                        dot += x[j] * codes[j];
                    acc[t] += (dot + sums[t * groups + g] * o) * s;
                }
            }
            for (int t = 0; t < m; ++t)
                out[t * n + row] = acc[t] * sx[t];
        }
    }
}
