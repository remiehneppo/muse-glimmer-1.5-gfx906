#pragma once
#include <hip/hip_runtime.h>

namespace muse {
// Standalone cases supply sx by value. Chained projections consume it on device.
__device__ inline float read_scale(float sx) { return sx; }
__device__ inline float read_scale(const float *sx) { return *sx; }
} // namespace muse
