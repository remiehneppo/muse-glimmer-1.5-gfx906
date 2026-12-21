#include "engine.hpp"
#include "graph.hpp"
#include <array>
#include <chrono>
#include <string>

namespace muse {
namespace {
constexpr int groups = (vocab + 255) / 256;
struct Layer {
    const float *pre, *post, *pre_ffn, *post_ffn, *qw, *kw;
    const Q4 *q, *k, *v, *gate, *wo, *up, *fg, *down;
    KV kv;
};

struct Stream {
    hipStream_t handle{};
    Stream() { HIP(hipStreamCreateWithFlags(&handle, hipStreamNonBlocking)); }
    ~Stream() { (void)hipStreamDestroy(handle); }
};

struct Event {
    hipEvent_t handle{};
    Event() { HIP(hipEventCreate(&handle)); }
    ~Event() { (void)hipEventDestroy(handle); }
};

struct Workspace {
    float *x, *u, *q, *k, *v, *g, *att, *gate, *up, *logits;
    A8 *a;
    float2 *rope;
    Partial *partial;
    Candidate *winners;
    int *ids, *status;
    size_t layout(uint8_t *base, int m, int capacity) {
        size_t offset = 0;
        auto take = [&]<class T>(T *&ptr, size_t n) {
            ptr = base ? reinterpret_cast<T *>(base + offset) : nullptr;
            offset = (offset + n * sizeof(T) + 255) & ~size_t(255);
        };
        take(x, m * hidden);
        take(u, m * hidden);
        take(q, m * 4096);
        take(k, m * 256);
        take(v, m * 256);
        take(g, m * 4096);
        take(att, m * 4096);
        take(gate, m * ffn);
        take(up, m * ffn);
        take(a, m * ffn / 32);
        take(rope, m * 64);
        take(partial, decode_splits(capacity - 1) * 32);
        take(logits, vocab);
        take(winners, groups);
        take(ids, capacity);
        take(status, 2);
        return offset;
    }
};
} // namespace

struct Engine::State {
    Plan plan;
    std::vector<int> history;
    int last = -1;
    bool valid = true;
    Buffer memory;
    Stream stream;
    Event begin, ready, end;
    Workspace ws;
    std::array<Layer, layers> layer;
    const Q4 *embedding, *output;
    const float *final_norm;

    State(Model &model, Plan p, size_t available) : plan(p.capacity, p.chunk, p.cache) {
        history.reserve(plan.capacity);
        constexpr size_t weights = file_bytes - header_bytes;
        size_t bytes;
        for (;;) {
            bytes = weights + plan.kv_bytes() + ws.layout(nullptr, plan.chunk, plan.capacity);
            auto rc = bytes > available ? hipErrorOutOfMemory : hipMalloc(&memory.ptr, bytes);
            if (rc == hipSuccess)
                break;
            if (rc != hipErrorOutOfMemory)
                HIP(rc);
            if (plan.chunk == 1)
                throw std::runtime_error("VRAM allocation failed, need " + std::to_string(bytes) +
                                         " bytes, available " + std::to_string(available));
            (void)hipGetLastError();
            int next = 1;
            while (2 * next < plan.chunk)
                next *= 2;
            plan = Plan(plan.capacity, next, plan.cache);
        }
        auto *base = memory.as<uint8_t>();
        auto *cache = base + weights;
        ws.layout(cache + plan.kv_bytes(), plan.chunk, plan.capacity);
        std::cerr << "allocation=" << bytes << " KV=" << plan.kv_bytes() << " chunk=" << plan.chunk
                  << '\n';
        std::vector<uint8_t> staging(8 << 20);
        for (size_t off = 0; off < weights;) {
            size_t n = std::min(staging.size(), weights - off);
            model.read(header_bytes + off, staging.data(), n);
            HIP(hipMemcpy(base + off, staging.data(), n, hipMemcpyHostToDevice));
            off += n;
        }
        HIP(hipDeviceSynchronize());
        std::string prefix;
        auto ptr = [&](const char *name) {
            return base + (tensor(prefix + name + ".weight").offset - header_bytes);
        };
        auto mat = [&](const char *name) { return reinterpret_cast<const Q4 *>(ptr(name)); };
        auto vec = [&](const char *name) { return reinterpret_cast<const float *>(ptr(name)); };
        embedding = mat("token_embd");
        output = mat("output");
        final_norm = vec("output_norm");
        for (int i = 0; i < layers; ++i) {
            prefix = "blk." + std::to_string(i) + ".";
            layer[i] = {vec("attn_norm"),
                        vec("post_attention_norm"),
                        vec("ffn_norm"),
                        vec("post_ffw_norm"),
                        vec("attn_q_norm"),
                        vec("attn_k_norm"),
                        mat("attn_q"),
                        mat("attn_k"),
                        mat("attn_v"),
                        mat("attn_gate"),
                        mat("attn_output"),
                        mat("ffn_up"),
                        mat("ffn_gate"),
                        mat("ffn_down"),
                        {cache, plan.slots(i), plan.q8(i)}};
            cache += plan.layer_bytes(i);
        }
    }

    void run(int pos, int offset, int m, bool head, bool timed) {
        auto s = stream.handle;
        auto &w = ws;
        int *err = w.status + 1;
        gather<<<dim3(hidden / 256, m), 64, 0, s>>>(embedding, w.ids + offset, w.x);
        HIP(hipGetLastError());
        norm<<<m, 256, 0, s>>>(w.x, nullptr, nullptr, w.x);
        HIP(hipGetLastError());
        rope_table<<<m, 64, 0, s>>>(w.rope, pos);
        HIP(hipGetLastError());
        auto quant = [&](float *x, int size) {
            quantize<<<(size + 255) / 256, 256, 0, s>>>(x, w.a, size, err);
            HIP(hipGetLastError());
        };
        auto project = [&](const Q4 *a, float *y, int k, int n) {
            if (m == 1)
                gemv<<<n, 64, 0, s>>>(a, w.a, y, k / 256);
            else
                gemm<<<dim3(n / 64, (m + 63) / 64), 256, 0, s>>>(a, w.a, y, m, n, k / 256);
            HIP(hipGetLastError());
        };
        for (int i = 0; i < layers; ++i) {
            auto &b = layer[i];
            bool local = !Plan::global(i);
            norm<<<m, 256, 0, s>>>(w.x, b.pre, nullptr, w.u);
            HIP(hipGetLastError());
            quant(w.u, m * hidden);
            project(b.q, w.q, hidden, 4096);
            project(b.k, w.k, hidden, 256);
            project(b.v, w.v, hidden, 256);
            project(b.gate, w.g, hidden, 4096);
            prepare<<<dim3(34, m), 64, 0, s>>>(w.q, w.k, b.qw, b.kw, local ? w.rope : nullptr);
            HIP(hipGetLastError());
            append<<<dim3(4, m), 128, 0, s>>>(b.kv, pos, w.k, w.v, err);
            HIP(hipGetLastError());
            int splits = (m == 1 && !local) ? decode_splits(pos) : 1;
            attention<<<dim3(32, m, splits), 64, 0, s>>>(w.q, b.kv, pos, local, w.partial, w.att);
            HIP(hipGetLastError());
            if (splits > 1)
                merge<<<32, 128, 0, s>>>(w.partial, splits, w.att);
            HIP(hipGetLastError());
            gated<<<m * 4096 / 256, 256, 0, s>>>(w.att, w.g, false);
            HIP(hipGetLastError());
            quant(w.att, m * 4096);
            project(b.wo, w.u, 4096, hidden);
            norm<<<m, 256, 0, s>>>(w.u, b.post, w.x, w.x);
            HIP(hipGetLastError());
            norm<<<m, 256, 0, s>>>(w.x, b.pre_ffn, nullptr, w.u);
            HIP(hipGetLastError());
            quant(w.u, m * hidden);
            project(b.fg, w.gate, hidden, ffn);
            project(b.up, w.up, hidden, ffn);
            gated<<<m * ffn / 256, 256, 0, s>>>(w.up, w.gate, true);
            HIP(hipGetLastError());
            quant(w.up, m * ffn);
            project(b.down, w.u, ffn, hidden);
            norm<<<m, 256, 0, s>>>(w.u, b.post_ffn, w.x, w.x);
            HIP(hipGetLastError());
        }
        if (head) {
            norm<<<1, 256, 0, s>>>(w.x + (m - 1) * hidden, final_norm, nullptr, w.u);
            HIP(hipGetLastError());
            quant(w.u, hidden);
            gemv<<<vocab, 64, 0, s>>>(output, w.a, w.logits, hidden / 256);
            HIP(hipGetLastError());
            greedy<false><<<groups, 256, 0, s>>>(w.logits, w.winners, w.status, err);
            HIP(hipGetLastError());
            if (timed)
                HIP(hipEventRecord(ready.handle, s));
            greedy<true><<<1, 256, 0, s>>>(w.logits, w.winners, w.status, err);
            HIP(hipGetLastError());
        }
    }
};

Engine::Engine(const char *path, Plan plan) {
    auto available = require_mi50();
    auto start = std::chrono::steady_clock::now();
    Model model(path);
    auto verified = std::chrono::steady_clock::now();
    state = std::make_unique<State>(model, plan, available);
    using ms = std::chrono::duration<double, std::milli>;
    std::cerr << "verify_ms=" << ms(verified - start).count()
              << " load_ms=" << ms(std::chrono::steady_clock::now() - verified).count() << '\n';
}
Engine::~Engine() = default;
Plan Engine::plan() const {
    return state->plan;
}
int Engine::position() const {
    return int(state->history.size());
}
void Engine::reset() {
    HIP(hipStreamSynchronize(state->stream.handle));
    state->history.clear();
    state->last = -1;
    state->valid = true;
}

int Engine::prefill(std::span<const int> prompt) {
    if (!state->valid)
        throw std::runtime_error("invalid context, reset required");
    plan().validate(0, prompt);
    if (!extends(prompt, state->history))
        reset();
    auto suffix = prompt.subspan(position());
    return suffix.empty() ? state->last : forward(suffix);
}

int Engine::forward(std::span<const int> ids, std::span<float> logits, Timing *timing) {
    auto &t = *state;
    if (!t.valid)
        throw std::runtime_error("invalid context, reset required");
    t.plan.validate(position(), ids);
    if (!logits.empty() && logits.size() != vocab)
        throw std::invalid_argument("wrong logits size");
    auto s = t.stream.handle;
    t.valid = false;
    int status[2]{};
    try {
        HIP(hipMemsetAsync(t.ws.status, 0, sizeof(status), s));
        HIP(hipMemcpyAsync(t.ws.ids, ids.data(), ids.size_bytes(), hipMemcpyHostToDevice, s));
        if (timing)
            HIP(hipEventRecord(t.begin.handle, s));
        for (int offset = 0; offset < int(ids.size());) {
            int m = std::min(int(ids.size()) - offset, t.plan.chunk);
            t.run(position() + offset, offset, m, offset + m == int(ids.size()), timing != nullptr);
            offset += m;
        }
        HIP(hipMemcpyAsync(status, t.ws.status, sizeof(status), hipMemcpyDeviceToHost, s));
        if (!logits.empty())
            HIP(hipMemcpyAsync(logits.data(), t.ws.logits, logits.size_bytes(), hipMemcpyDeviceToHost,
                               s));
        if (timing)
            HIP(hipEventRecord(t.end.handle, s));
        HIP(hipStreamSynchronize(s));
        if (timing) {
            HIP(hipEventElapsedTime(&timing->to_logits_ms, t.begin.handle, t.ready.handle));
            HIP(hipEventElapsedTime(&timing->total_ms, t.begin.handle, t.end.handle));
        }
        if (status[1] || status[0] < 0 || status[0] >= vocab)
            throw std::runtime_error("nonfinite value, invalid scale or result");
    } catch (...) {
        (void)hipStreamSynchronize(s);
        t.history.clear();
        t.last = -1;
        throw;
    }
    t.history.insert(t.history.end(), ids.begin(), ids.end());
    t.last = status[0];
    t.valid = true;
    return t.last;
}
} // namespace muse
