#pragma once
#include <cstdint>

namespace muse {
#ifdef __HIP__
__host__ __device__
#endif
inline float a8_scale(float amax) {
    float s = amax / 127.f;
    s = s < 0x1p-24f ? 0x1p-24f : (s > 65504.0f ? 65504.0f : s);
    return float(_Float16(s));
}

#ifdef __HIP__
__host__ __device__
#endif
inline int8_t a8_code(float value, float scale) {
    float q = __builtin_rintf(value / scale);
    if (!__builtin_isfinite(q)) return 0;
    return int8_t(q < -127.f ? -127.f : q > 127.f ? 127.f : q);
}
} // namespace muse
