#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>

namespace muse {
constexpr int hidden = 6656, ffn = 19968, vocab = 202048, layers = 52;
constexpr int window = 2048, max_context = 1 << 20;
constexpr uint64_t header_bytes = 13123680, file_bytes = 15686273120;
constexpr int eos = 200001, eot = 200008;
struct Tensor {
    std::string_view name;
    int k, n;
    uint64_t offset, bytes;
};
std::span<const Tensor> tensors();
const Tensor &tensor(std::string_view name);

class Model {
    std::unique_ptr<FILE, int (*)(FILE *)> file{nullptr, fclose};

  public:
    explicit Model(const char *path);
    void read(uint64_t offset, void *dst, size_t bytes);
};

enum class Cache { P1, QG, Q };
inline Cache parse_cache(std::string_view mode) {
    return mode == "P1"   ? Cache::P1
           : mode == "QG" ? Cache::QG
           : mode == "Q"  ? Cache::Q
                          : throw std::invalid_argument("unknown KV format");
}
struct Plan {
    int capacity, chunk, ring;
    Cache cache;
    Plan(int c, int u, Cache format = Cache::P1);
    static bool global(int i) { return i % 4 == 3; }
    int slots(int i) const { return global(i) ? capacity : ring; }
    bool q8(int i) const { return cache == Cache::Q || (cache == Cache::QG && global(i)); }
    uint64_t layer_bytes(int i) const { return uint64_t(slots(i)) * (q8(i) ? 544 : 1024); }
    uint64_t kv_bytes() const { return 39 * layer_bytes(0) + 13 * layer_bytes(3); }
    void validate(int pos, std::span<const int> ids, int reserve = 0) const;
};
} // namespace muse
