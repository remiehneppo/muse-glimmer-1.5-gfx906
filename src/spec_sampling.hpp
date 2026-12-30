#pragma once
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace muse {
enum class DraftSampling { Off, Greedy, Probabilistic, Auto };

inline DraftSampling parse_draft_sampling(std::string_view mode) {
    if (mode == "off")
        return DraftSampling::Off;
    if (mode == "greedy")
        return DraftSampling::Greedy;
    if (mode == "probabilistic")
        return DraftSampling::Probabilistic;
    if (mode == "auto")
        return DraftSampling::Auto;
    throw std::invalid_argument("expected --spec-draft-sampling off|greedy|probabilistic|auto");
}

struct SamplerConfig {
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    uint64_t seed = 906;

    bool greedy() const { return temperature <= 0.0f || top_k == 1; }
};

inline const char *dflash_fallback(const SamplerConfig &sampler, DraftSampling mode,
                                   bool has_assistant, int chunk, int block,
                                   bool image = false, bool aligned = true) {
    if (image)
        return "vision";
    if (!has_assistant)
        return "no_assistant";
    if (chunk < block)
        return "chunk";
    if (!sampler.greedy()) {
        if (mode == DraftSampling::Off)
            return "off";
        if (sampler.top_k < 2 || sampler.top_k > 64)
            return "top_k";
    }
    return aligned ? "" : "unaligned";
}

#ifdef __HIPCC__
template <int N> struct Distribution {
    int ids[N];
    double mass[N];
};

struct SpecSamples {
    float temperature;
    int accepted[16];
    double proposal[16], acceptance[16], target[16];
    uint64_t after[16];
    Distribution<16> q[16];
    Distribution<64> p[16];
};

__device__ inline uint64_t next_target_state(uint64_t s) {
    if (!s)
        s = 0x9e3779b97f4a7c15ULL;
    s ^= s >> 12;
    s ^= s << 25;
    return s ^ (s >> 27);
}

__device__ inline double uniform53(uint64_t bits) {
    return double(bits >> 11) * 0x1p-53;
}

// SplitMix64 finalizer. Domain-separated draws are indexed by the committed
// target state, so rollback and session restore need only the existing cursor.
__device__ inline double auxiliary_draw(uint64_t state, uint64_t domain) {
    uint64_t z = state + domain;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return uniform53(z ^ (z >> 31));
}

__launch_bounds__(64)
__global__ void prepare_spec_samples(SpecSamples *buf, const uint64_t *rng, float temp) {
    int i = threadIdx.x;
    if (i >= 16)
        return;
    uint64_t state = *rng;
    for (int j = 0; j <= i; ++j)
        state = next_target_state(state);
    if (!i)
        buf->temperature = temp;
    buf->after[i] = state;
    buf->proposal[i] = auxiliary_draw(state, 0x9e3779b97f4a7c15ULL);
    buf->acceptance[i] = auxiliary_draw(state, 0x3c6ef372fe94f82aULL);
    buf->target[i] = uniform53(state * 0x2545F4914F6CDD1DULL);
}

// Each wave handles one conditional row. Rows following the first rejection
// are discarded. The final row already contains the target bonus draw.
__launch_bounds__(64)
__global__ void reject_drafts(SpecSamples *buf, const int *drafts, int *preds) {
    int i = blockIdx.x, lane = threadIdx.x;
    if (lane >= 64)
        return;
    const auto &p = buf->p[i];
    const auto &q = buf->q[i];
    double px = p.mass[lane];
    double qx = 0;
    for (int j = 0; j < 16; ++j)
        if (q.ids[j] == p.ids[lane])
            qx += q.mass[j];
    __shared__ double residual[64];
    residual[lane] = fmax(0., px - qx);
    bool accept = p.ids[lane] == drafts[i] && qx > 0 && buf->acceptance[i] * qx < px;
    bool accepted = __any(accept);
    __syncthreads();
    if (lane)
        return;
    buf->accepted[i] = accepted;
    if (accepted) {
        preds[i] = drafts[i];
        return;
    }
    double sum = 0;
    for (int j = 0; j < 64; ++j)
        sum += residual[j];
    if (!(sum > 0))
        return; // Retain the target draw for degenerate residuals.
    double draw = buf->target[i] * sum;
    for (int j = 0; j < 64; ++j) {
        if (residual[j] <= 0)
            continue;
        preds[i] = p.ids[j];
        draw -= residual[j];
        if (draw < 0)
            break;
    }
}

// Append the first mismatch index to the result vector. The host needs only
// the anchor and accepted predictions to reconstruct the committed prefix.
__launch_bounds__(64)
__global__ void matching_prefix(const SpecSamples *buf, const int *drafts, int *preds, int rows,
                                bool probabilistic) {
    int i = threadIdx.x;
    bool mismatch = i < 16 && i < rows - 1 &&
                    !(probabilistic ? buf->accepted[i] : preds[i] == drafts[i]);
    auto mask = __ballot(mismatch);
    if (!i)
        preds[rows] = mask ? __ffsll(mask) - 1 : rows - 1;
}
#endif
} // namespace muse
