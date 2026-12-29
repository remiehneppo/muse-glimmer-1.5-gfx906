#pragma once
#include <cmath>

namespace muse {
#ifdef __HIP__
__host__ __device__
#endif
inline float swiglu(float gate, float up) {
    float sigmoid = expf(-(fmaxf(0.f, -gate) + log1pf(expf(-fabsf(gate)))));
    return (gate * sigmoid) * up;
}

} // namespace muse
