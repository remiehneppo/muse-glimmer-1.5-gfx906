#include "graph.hpp"
#include <cmath>
#include <random>
#include <vector>

using namespace muse;

template <class T> void upload(Buffer &buf, const std::vector<T> &data) {
    buf.allocate(data.size() * sizeof(T));
    HIP(hipMemcpy(buf.ptr, data.data(), data.size() * sizeof(T), hipMemcpyHostToDevice));
}

template <class T> void download(std::vector<T> &data, const Buffer &buf) {
    HIP(hipGetLastError());
    HIP(hipDeviceSynchronize());
    HIP(hipMemcpy(data.data(), buf.ptr, data.size() * sizeof(T), hipMemcpyDeviceToHost));
}

void projection_test(int blocks) {
    constexpr int rows = 64, max_m = 65;
    int count = blocks * rows;
    std::mt19937 rng(906);
    std::vector<Q4> weights(count);
    std::vector<uint8_t> data(count * 128);
    std::vector<Factors> meta(count * 8);
    std::vector<Scales> scales(count);
    Packed pack{data.data(), meta.data(), scales.data()};
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < blocks; ++b) {
            auto &w = weights[r * blocks + b];
            w.d = _Float16(.001f);
            w.dmin = _Float16(.003f);
            for (auto &v : w.meta)
                v = r < 2 ? r * 255 : rng();
            for (auto &v : w.codes)
                v = r < 2 ? r * 255 : rng();
            pack.put(2 * ((r / 2) * blocks + b) + r % 2, w);
        }
    std::vector<float> x(max_m * blocks * 256);
    std::vector<A8> a(x.size() / 32);
    for (size_t i = 0; i < a.size(); ++i) {
        float scale = (i % 4) * 0.00390625f;
        a[i].dx = _Float16(scale);
        for (int j = 0; j < 32; ++j) {
            float v = j == 0 ? 127 : j == 1 ? -.5f : j == 2 ? .5f : int(rng() % 255) - 127;
            x[32 * i + j] = scale * v;
            a[i].codes[j] = scale == 0 ? 0 : int(roundf(v));
            a[i].sum += a[i].codes[j];
        }
    }
    Buffer w, d, p, s, src, act, out, error;
    upload(w, weights);
    upload(d, data);
    upload(p, meta);
    upload(s, scales);
    upload(src, x);
    Packed device{d.as<uint8_t>(), p.as<Factors>(), s.as<Scales>()};
    act.allocate(a.size() * sizeof(A8));
    out.allocate(max_m * rows * sizeof(float));
    error.allocate(sizeof(int));
    HIP(hipMemset(error.ptr, 0, sizeof(int)));
    quantize<<<x.size() / 256, 256>>>(src.as<float>(), act.as<A8>(), int(x.size()), error.as<int>());
    auto observed = a;
    download(observed, act);
    std::vector<int> flag(1);
    download(flag, error);
    if (flag[0] || memcmp(a.data(), observed.data(), a.size() * sizeof(A8)))
        throw std::runtime_error("K03 byte mismatch");
    std::vector<float> ref(rows * max_m);
    for (int m = 0; m < max_m; ++m)
        for (int r = 0; r < rows; ++r) {
            double sum = 0;
            for (int b = 0; b < blocks; ++b)
                for (int i = 0; i < 256; ++i) {
                    auto &v = a[(m * blocks + b) * 8 + i / 32];
                    sum += double(decode(weights[r * blocks + b], i)) * v.codes[i % 32] * float(v.dx);
                }
            ref[m * rows + r] = float(sum);
        }
    auto verify = [&](int m, const char *name) {
        std::vector<float> got(rows * m);
        download(got, out);
        for (size_t i = 0; i < got.size(); ++i)
            if (!(fabsf(got[i] - ref[i]) <= 1e-4f * (1 + fabsf(ref[i]))))
                throw std::runtime_error(std::string(name) + " mismatch at " + std::to_string(i));
    };
    gemv<<<rows, 64>>>(w.as<Q4>(), act.as<A8>(), out.as<float>(), blocks);
    verify(1, "GEMV");
    paired_gemv<<<rows / 2, 64>>>(device, act.as<A8>(), out.as<float>(), blocks);
    verify(1, "paired GEMV");
    for (int m : {1, 5, 6, 16, 17, 32, 33, 48, 49, 64, 65}) {
        dim3 grid(1, (m + 63) / 64);
        gemm<<<grid, 256>>>(w.as<const Q4>(), act.as<A8>(), out.as<float>(), m, rows, blocks);
        verify(m, "GEMM");
        gemm<<<grid, 256>>>(device, act.as<A8>(), out.as<float>(), m, rows, blocks);
        verify(m, "paired GEMM");
    }
    std::cout << "projection K=" << blocks * 256 << " PASS\n";
}

void kv_test(bool local, bool q8) {
    // Cross two physical wraps, W and R. Even heads use a uniform mean, odd heads a nonuniform softmax.
    constexpr int chunk = 5, total = 4111;
    int slots = local ? window + chunk : total;
    Buffer storage, keys, values, queries, out, err, parts;
    storage.allocate(size_t(slots) * (q8 ? 544 : 1024));
    keys.allocate(chunk * 256 * sizeof(float));
    values.allocate(chunk * 256 * sizeof(float));
    std::vector<float> q(chunk * 4096);
    for (int h = 1; h < chunk * 32; h += 2)
        q[h * 128 + 65] = 0.0625f;
    upload(queries, q);
    out.allocate(chunk * 4096 * sizeof(float));
    parts.allocate(32 * 3 * sizeof(Partial));
    err.allocate(sizeof(int));
    HIP(hipMemset(err.ptr, 0, sizeof(int)));
    KV kv{storage.ptr, slots, q8};
    auto signal = [](int t, int h) { return float((t % 7) - 3 + h) * (127.f / 256); };
    auto key = [](int t, int h) { return float((t % 5) - 2) * (h ? -127.f : 127.f); };
    std::vector<float> v(chunk * 256), k(chunk * 256);
    for (int p = 0; p < total; p += chunk) {
        int n = std::min(chunk, total - p);
        for (int t = 0; t < n; ++t)
            for (int i = 0; i < 256; ++i)
                v[t * 256 + i] = signal(t + p, i / 128);
        for (int t = 0; t < n; ++t)
            for (int h = 0; h < 2; ++h)
                k[t * 256 + h * 128 + 65] = key(t + p, h);
        HIP(hipMemcpy(keys.ptr, k.data(), n * 256 * sizeof(float), hipMemcpyHostToDevice));
        HIP(hipMemcpy(values.ptr, v.data(), n * 256 * sizeof(float), hipMemcpyHostToDevice));
        append<<<dim3(4, n), 128>>>(kv, p, keys.as<float>(), values.as<float>(), err.as<int>());
        HIP(hipGetLastError());
        if (p > 0 && (p < 2040 || (p > 2060 && p < 4090)))
            continue;
        int s = n == 1 ? 3 : 1;
        attention<<<dim3(32, n, s), 64>>>(queries.as<float>(), kv, p, local, parts.as<Partial>(),
                                          out.as<float>());
        HIP(hipGetLastError());
        if (s > 1)
            merge<<<32, 128>>>(parts.as<Partial>(), s, out.as<float>());
        std::vector<float> got(n * 4096);
        download(got, out);
        for (int t = 0; t < n; ++t) {
            int first = local ? std::max(p + t - window + 1, 0) : 0;
            for (int h = 0; h < 2; ++h) {
                double ref[2]{}, mass = 0;
                for (int j = first; j <= p + t; ++j) {
                    double weight = std::exp(key(j, h) * 0.0625 / std::sqrt(128.));
                    mass += weight;
                    ref[0] += signal(j, h);
                    ref[1] += weight * signal(j, h);
                }
                ref[0] /= p + t - first + 1;
                ref[1] /= mass;
                for (int i = 0; i < 2048; ++i)
                    if (!(std::abs(got[t * 4096 + h * 2048 + i] - ref[(i / 128) % 2]) < 1e-4))
                        throw std::runtime_error("KV mask, addressing or split mismatch");
            }
        }
    }
    std::vector<int> status(1);
    download(status, err);
    if (status[0])
        throw std::runtime_error("unexpected KV arithmetic error");
    std::cout << "KV local=" << local << " q8=" << q8 << " PASS\n";
}

void sample_test() {
    Buffer logits, winners, status;
    std::vector<float> input(vocab, -1);
    input[17] = input[vocab - 1] = 1e6f;
    upload(logits, input);
    constexpr int n = (vocab + 255) / 256;
    winners.allocate(n * sizeof(Candidate));
    status.allocate(2 * sizeof(int));
    HIP(hipMemset(status.ptr, 0, 2 * sizeof(int)));
    greedy<false><<<n, 256>>>(logits.as<float>(), winners.as<Candidate>(), status.as<int>(),
                              status.as<int>() + 1);
    HIP(hipGetLastError());
    greedy<true><<<1, 256>>>(logits.as<float>(), winners.as<Candidate>(), status.as<int>(),
                             status.as<int>() + 1);
    std::vector<int> got(2);
    download(got, status);
    if (got[0] != 17 || got[1])
        throw std::runtime_error("greedy tie failed");
    download(input, logits);
    if (input[17] != 20 || input.back() != 20)
        throw std::runtime_error("softcap failed");
}

// Projection-only A/B. Keep both representations of one layer, never two models.
void compare_ffn(Model &model, bool down) {
    int k = down ? ffn : hidden;
    int n = down ? hidden : 2 * ffn;
    int blocks = k / 256, count = n * blocks;
    std::vector<Q4> raw(count);
    if (down) {
        auto &w = tensor("blk.0.ffn_down.weight");
        model.read(w.offset, raw.data(), w.bytes);
    } else {
        for (int i = 0; i < 2; ++i) {
            auto &w = tensor(i ? "blk.0.ffn_up.weight" : "blk.0.ffn_gate.weight");
            model.read(w.offset, raw.data() + i * count / 2, w.bytes);
        }
    }
    std::vector<uint8_t> payload(count * 128);
    std::vector<Factors> meta(count * 8);
    std::vector<Scales> scales(count);
    Packed packed{payload.data(), meta.data(), scales.data()};
    auto row = [=](int i) { return down ? i : i / 2 + (i % 2) * (n / 2); };
    for (int i = 0; i < n; ++i)
        for (int b = 0; b < blocks; ++b)
            packed.put(2 * ((i / 2) * blocks + b) + i % 2, raw[row(i) * blocks + b]);
    std::mt19937 rng(906);
    std::vector<A8> input(512 * k / 32);
    for (auto &a : input) {
        a.dx = _Float16(1.f / 128);
        for (auto &v : a.codes) {
            v = int(rng() % 255) - 127;
            a.sum += v;
        }
    }
    Buffer w, d, p, s, x, out;
    upload(w, raw);
    upload(d, payload);
    upload(p, meta);
    upload(s, scales);
    upload(x, input);
    Packed device{d.as<uint8_t>(), p.as<Factors>(), s.as<Scales>()};
    out.allocate(512 * n * sizeof(float));
    hipEvent_t begin, end;
    HIP(hipEventCreate(&begin));
    HIP(hipEventCreate(&end));
    for (int m : {1, 16, 64, 65, 512}) {
        auto run = [&](bool paired) {
            if (paired) {
                if (m == 1)
                    paired_gemv<<<n / 2, 64>>>(device, x.as<A8>(), out.as<float>(), blocks);
                else
                    gemm<<<dim3(n / 64, (m + 63) / 64), 256>>>(device, x.as<A8>(), out.as<float>(), m,
                                                               n, blocks);
            } else {
                int rows = down ? n : n / 2;
                for (int r = 0; r < n; r += rows) {
                    auto *a = w.as<const Q4>() + r * blocks;
                    auto *y = out.as<float>() + r * m;
                    if (m == 1)
                        gemv<<<rows, 64>>>(a, x.as<A8>(), y, blocks);
                    else
                        gemm<<<dim3(rows / 64, (m + 63) / 64), 256>>>(a, x.as<A8>(), y, m, rows,
                                                                      blocks);
                }
            }
            HIP(hipGetLastError());
        };
        std::vector<float> ref(m * n), got(m * n);
        run(false);
        download(ref, out);
        run(true);
        download(got, out);
        for (int t = 0; t < m; ++t)
            for (int i = 0; i < n; ++i) {
                int j = down ? t * n + i : (i % 2) * (m * n / 2) + t * (n / 2) + i / 2;
                if (!std::isfinite(ref[j]) ||
                    !(fabsf(got[t * n + i] - ref[j]) <= 1e-4f * (1 + fabsf(ref[j]))))
                    throw std::runtime_error("FFN layout mismatch at M=" + std::to_string(m) +
                                             " row=" + std::to_string(i));
            }
        for (int rep = -2; rep < 5; ++rep)
            for (int pass = 0; pass < 2; ++pass) {
                bool paired = (rep + pass + 2) % 2;
                HIP(hipEventRecord(begin));
                run(paired);
                HIP(hipEventRecord(end));
                HIP(hipEventSynchronize(end));
                float ms;
                HIP(hipEventElapsedTime(&ms, begin, end));
                if (rep >= 0)
                    std::cout << "ffn=" << (down ? "down" : "gate_up") << " m=" << m
                              << " layout=" << (paired ? 148 : 144) << " pair=" << rep << " ms=" << ms
                              << " payload_GB_s=" << (count * 144.0) / (ms * 1e6) << '\n';
            }
    }
    HIP(hipEventDestroy(begin));
    HIP(hipEventDestroy(end));
}

int main(int argc, char **argv) try {
    if (argc > 2)
        throw std::invalid_argument("usage: muse-kernel-test [model.gguf]");
    require_mi50();
    sample_test();
    for (bool local : {false, true})
        for (bool q8 : {false, true})
            kv_test(local, q8);
    for (int k : {4096, 6656, 19968})
        projection_test(k / 256);
    if (argc == 2) {
        Model model(argv[1]);
        compare_ffn(model, false);
        compare_ffn(model, true);
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
