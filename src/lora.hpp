#pragma once
#include "container.hpp"
#include "lora_kernels.hpp"
#ifdef __HIPCC__
#include "device.hpp"
#include "hip_bench.hpp"
#endif
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace muse {

struct LoraPinSpec {
    const char *name;
    const char *repo;
    const char *revision;
    int rank;
    float expected_alpha;
    bool has_embed;
    const char *alpha_key;
    const char *weights_file;
    uint64_t weights_bytes;
    const char *weights_sha256;
    const char *config_file;
    uint64_t config_bytes;
    const char *config_sha256;
};

inline const LoraPinSpec *find_lora_pin(const std::string &name) {
    static constexpr LoraPinSpec kPins[] = {
        {"AtomicChat", "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
         "e7a89419e5ef0e888720dd2eca9c7e76fdbfb9a2", 1, 1.0f, true, "adapter.lora_alpha",
         "Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf", 8624800ULL,
         "1afe795017403bdf4c4477d555c5334e3a68da3682043f3b2a2dce2d677ef6b1", nullptr, 0ULL,
         nullptr},
        {"mrfakename", "mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF",
         "765cb7ae2727d12af19b7b1ab97ff3bab1cf8e64", 2, 0.0f, false, "adapter.lora.alpha",
         "abliteration-lora.gguf", 15563232ULL,
         "97a585bd2b44ab335f3612791dc581679fbf6e980e3a3c77fcbbdcc90a64a123", nullptr, 0ULL,
         nullptr},
        {"meepen", "meepen/Muse-Glimmer-1.5-30B-heretic-v2-lora",
         "e4092260f28f795d9a9f68b91c160e264e355a98", 8, 8.0f, false, nullptr,
         "adapter_model.safetensors", 62224320ULL,
         "2a2b58b3be9f68c1f20239f3776032d4dcb7019d510b087408bb1e057dfb4d45", "adapter_config.json",
         1134ULL, "6bd8e0dc39efe32b8aa79fdad11d65e6ab3e1280dc7678e4f66ec6da14067deb"},
    };
    for (const auto &p : kPins) {
        if (name == p.name)
            return &p;
    }
    return nullptr;
}

struct ParsedLoraTensor {
    std::string name;
    std::vector<uint64_t> shape; // [rows, cols]
    std::vector<float> data;
};

struct ParsedLoraHost {
    std::string name;
    std::string revision;
    std::string sha256;
    int rank = 0;
    float alpha = 0.0f;
    bool has_embed = false;
    std::unordered_map<std::string, ParsedLoraTensor> tensors;
};

namespace detail_lora {

inline uint32_t rd_u32(const uint8_t *p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i)
        v |= uint32_t(p[i]) << (8 * i);
    return v;
}
inline uint64_t rd_u64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i)
        v |= uint64_t(p[i]) << (8 * i);
    return v;
}
inline float rd_f32(const uint8_t *p) {
    uint32_t u = rd_u32(p);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline std::string hex_digest(const std::array<uint8_t, 32> &d) {
    static const char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[2 * i] = kHex[d[i] >> 4];
        out[2 * i + 1] = kHex[d[i] & 0xF];
    }
    return out;
}

inline std::vector<uint8_t> read_exact_verified(const std::filesystem::path &p, uint64_t exp_bytes,
                                                const char *exp_sha) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f)
        throw std::runtime_error("cannot open adapter file: " + p.string());
    auto sz = f.tellg();
    if (sz < 0 || static_cast<uint64_t>(sz) != exp_bytes)
        throw std::runtime_error("wrong file length for adapter file: " + p.string());
    std::vector<uint8_t> buf(static_cast<size_t>(exp_bytes));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(exp_bytes)))
        throw std::runtime_error("failed reading adapter file: " + p.string());
    std::string got = hex_digest(muse::sha256(buf.data(), buf.size()));
    if (got != exp_sha)
        throw std::runtime_error("SHA-256 mismatch for adapter file: " + p.string());
    return buf;
}

inline std::map<std::string, std::pair<uint64_t, uint64_t>> expected_lora_shapes(
    const std::string &name, int rank, bool has_embed) {
    std::map<std::string, std::pair<uint64_t, uint64_t>> exp;
    for (int i = 0; i < 52; ++i) {
        for (auto [suffix, short_n, width] :
             {std::tuple{"self_attn.o_proj", "attn_output", 4096ULL},
              std::tuple{"mlp.down_proj", "ffn_down", 19968ULL}}) {
            std::string ka, kb;
            if (name == "meepen") {
                std::string pfx = "base_model.model.model.language_model.layers." +
                                  std::to_string(i) + "." + suffix;
                ka = pfx + ".lora_A.weight";
                kb = pfx + ".lora_B.weight";
            } else {
                ka = "blk." + std::to_string(i) + "." + short_n + ".weight.lora_a";
                kb = "blk." + std::to_string(i) + "." + short_n + ".weight.lora_b";
            }
            exp[ka] = {uint64_t(rank), width};
            exp[kb] = {6656ULL, uint64_t(rank)};
        }
    }
    if (has_embed) {
        exp["token_embd.weight.lora_a"] = {202048ULL, uint64_t(rank)};
        exp["token_embd.weight.lora_b"] = {6656ULL, uint64_t(rank)};
    }
    return exp;
}

// Strict GGUF v3 parser matching tools/adapters.py::gguf.
inline ParsedLoraHost parse_gguf_bytes(const uint8_t *data, size_t len, const std::string &name,
                                       const std::string &rev, const std::string &sha, int rank,
                                       bool has_embed, const std::string &alpha_key) {
    size_t pos = 0;
    auto need = [&](size_t n) {
        if (n > len - pos)
            throw std::runtime_error("truncated GGUF adapter");
        const uint8_t *ptr = data + pos;
        pos += n;
        return ptr;
    };
    auto rd_str = [&]() -> std::string {
        uint64_t n = rd_u64(need(8));
        if (n > (1ULL << 20))
            throw std::runtime_error("excessive GGUF string length");
        const char *p = reinterpret_cast<const char *>(need(size_t(n)));
        return std::string(p, size_t(n));
    };

    if (std::memcmp(need(4), "GGUF", 4) != 0 || rd_u32(need(4)) != 3u)
        throw std::runtime_error("unexpected GGUF magic or version");
    uint64_t n_tensors = rd_u64(need(8));
    uint64_t n_kv = rd_u64(need(8));
    auto exp = expected_lora_shapes(name, rank, has_embed);
    if (n_tensors != exp.size())
        throw std::runtime_error("unexpected GGUF tensor count");

    std::unordered_map<std::string, std::string> s_meta;
    std::unordered_map<std::string, float> f_meta;
    std::unordered_map<std::string, uint32_t> u_meta;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string k = rd_str();
        if (s_meta.count(k) || f_meta.count(k) || u_meta.count(k))
            throw std::runtime_error("duplicate GGUF key: " + k);
        uint32_t kind = rd_u32(need(4));
        if (kind == 8u) {
            s_meta[k] = rd_str();
        } else if (kind == 6u) {
            f_meta[k] = rd_f32(need(4));
        } else if (kind == 4u && k == "general.alignment") {
            u_meta[k] = rd_u32(need(4));
        } else {
            throw std::runtime_error("unsupported GGUF metadata kind for key: " + k);
        }
    }

    auto check_s = [&](const char *k, const char *val) {
        auto it = s_meta.find(k);
        return it != s_meta.end() && it->second == val;
    };
    if (!check_s("general.type", "adapter") || !check_s("adapter.type", "lora") ||
        !check_s("general.architecture", "muse-glimmer"))
        throw std::runtime_error("unexpected GGUF adapter metadata");
    if (u_meta.count("general.alignment") && u_meta["general.alignment"] != 32u)
        throw std::runtime_error("unexpected GGUF alignment");
    const char *other_alpha =
        (alpha_key == "adapter.lora_alpha") ? "adapter.lora.alpha" : "adapter.lora_alpha";
    if (!f_meta.count(alpha_key) || f_meta.count(other_alpha) || s_meta.count(other_alpha))
        throw std::runtime_error("unexpected GGUF alpha key");
    float alpha = f_meta[alpha_key];
    if (!std::isfinite(alpha))
        throw std::runtime_error("non-finite GGUF alpha");

    struct Desc {
        std::string key;
        uint64_t rows;
        uint64_t cols;
        uint64_t offset;
    };
    std::vector<Desc> descs;
    descs.reserve(size_t(n_tensors));
    std::unordered_map<std::string, bool> seen;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        std::string key = rd_str();
        if (seen.count(key) || !exp.count(key))
            throw std::runtime_error("invalid or unexpected GGUF tensor: " + key);
        seen[key] = true;
        if (rd_u32(need(4)) != 2u)
            throw std::runtime_error("unexpected GGUF tensor ndims");
        uint64_t cols = rd_u64(need(8));
        uint64_t rows = rd_u64(need(8));
        if (std::pair<uint64_t, uint64_t>{rows, cols} != exp[key])
            throw std::runtime_error("unexpected GGUF tensor shape: " + key);
        if (rd_u32(need(4)) != 0u)
            throw std::runtime_error("expected FP32 GGUF tensor: " + key);
        uint64_t off = rd_u64(need(8));
        descs.push_back(Desc{std::move(key), rows, cols, off});
    }

    size_t data_start = (pos + 31u) & ~size_t(31u);
    if (data_start > len)
        throw std::runtime_error("truncated GGUF padding");
    std::sort(descs.begin(), descs.end(),
              [](const Desc &a, const Desc &b) { return a.offset < b.offset; });

    ParsedLoraHost out;
    out.name = name;
    out.revision = rev;
    out.sha256 = sha;
    out.rank = rank;
    out.alpha = alpha;
    out.has_embed = has_embed;

    uint64_t end = 0;
    for (const auto &d : descs) {
        if (d.offset != ((end + 31ULL) & ~31ULL))
            throw std::runtime_error("invalid GGUF tensor alignment/offset: " + d.key);
        uint64_t nbytes = d.rows * d.cols * 4ULL;
        end = d.offset + nbytes;
        if (data_start + end > len)
            throw std::runtime_error("truncated GGUF tensor payload: " + d.key);
        ParsedLoraTensor t;
        t.name = d.key;
        t.shape = {d.rows, d.cols};
        size_t cnt = size_t(d.rows * d.cols);
        t.data.resize(cnt);
        std::memcpy(t.data.data(), data + data_start + d.offset, size_t(nbytes));
        for (float v : t.data) {
            if (!std::isfinite(v))
                throw std::runtime_error("non-finite weight in GGUF tensor: " + d.key);
        }
        out.tensors.emplace(d.key, std::move(t));
    }
    uint64_t rem = len - data_start;
    if (rem != end && rem != ((end + 31ULL) & ~31ULL))
        throw std::runtime_error("unexpected GGUF trailing payload length");
    return out;
}

// Minimal strict JSON helpers sufficient for PEFT adapter_config.json and Safetensors headers.
inline void skip_ws(const std::string &s, size_t &i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r'))
        ++i;
}

inline std::string parse_json_str(const std::string &s, size_t &i) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"')
        throw std::runtime_error("expected JSON string");
    ++i;
    std::string out;
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\') {
            ++i;
            if (i >= s.size())
                throw std::runtime_error("unterminated JSON escape");
            if (s[i] == 'n')
                out.push_back('\n');
            else if (s[i] == 'r')
                out.push_back('\r');
            else if (s[i] == 't')
                out.push_back('\t');
            else
                out.push_back(s[i]);
        } else {
            out.push_back(s[i]);
        }
        ++i;
    }
    if (i >= s.size() || s[i] != '"')
        throw std::runtime_error("unterminated JSON string");
    ++i;
    return out;
}

inline void check_peft_config(const std::string &cfg_json) {
    auto has_exact = [&](const std::string &needle) {
        return cfg_json.find(needle) != std::string::npos;
    };
    if (!has_exact("\"base_model_name_or_path\": \"meta-models/Muse-Glimmer-1.5-30B\"") ||
        !has_exact("\"peft_type\": \"LORA\"") || !has_exact("\"bias\": \"none\"") ||
        !has_exact("\"use_dora\": false") || !has_exact("\"use_rslora\": false") ||
        !has_exact("\"fan_in_fan_out\": false") || !has_exact("\"lora_alpha\": 8") ||
        !has_exact("\"r\": 8")) {
        throw std::runtime_error("unexpected PEFT adapter_config.json fields");
    }
    // Verify target_modules includes only o_proj and down_proj
    auto tm = cfg_json.find("\"target_modules\"");
    if (tm == std::string::npos)
        throw std::runtime_error("missing PEFT target_modules");
    auto lb = cfg_json.find('[', tm);
    auto rb = cfg_json.find(']', lb == std::string::npos ? tm : lb);
    if (lb == std::string::npos || rb == std::string::npos)
        throw std::runtime_error("invalid PEFT target_modules");
    std::string mods = cfg_json.substr(lb, rb - lb + 1);
    if (mods.find("o_proj") == std::string::npos || mods.find("down_proj") == std::string::npos ||
        mods.find("q_proj") != std::string::npos || mods.find("gate_proj") != std::string::npos)
        throw std::runtime_error("unexpected PEFT target_modules list");
}

inline ParsedLoraHost parse_peft_bytes(const uint8_t *data, size_t len, const std::string &cfg_json,
                                       const std::string &name, const std::string &rev,
                                       const std::string &sha) {
    check_peft_config(cfg_json);
    if (len < 8)
        throw std::runtime_error("truncated PEFT safetensors");
    uint64_t hdr_len = rd_u64(data);
    if (hdr_len == 0 || hdr_len > (8ULL << 20) || 8ULL + hdr_len > len)
        throw std::runtime_error("invalid PEFT safetensors header length");
    std::string hdr(reinterpret_cast<const char *>(data + 8), size_t(hdr_len));
    size_t data_start = 8 + size_t(hdr_len);

    auto exp = expected_lora_shapes(name, 8, false);
    struct SfEntry {
        std::string key;
        uint64_t r, c, o0, o1;
    };
    std::vector<SfEntry> entries;
    size_t i = 0;
    skip_ws(hdr, i);
    if (i >= hdr.size() || hdr[i++] != '{')
        throw std::runtime_error("invalid safetensors JSON");
    std::unordered_map<std::string, bool> seen;
    while (true) {
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == '}')
            break;
        std::string key = parse_json_str(hdr, i);
        skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i++] != ':')
            throw std::runtime_error("expected ':' in safetensors header");
        if (key == "__metadata__") {
            // Skip balanced {...} object
            skip_ws(hdr, i);
            int depth = 0;
            do {
                if (i >= hdr.size())
                    throw std::runtime_error("unterminated __metadata__");
                if (hdr[i] == '"') {
                    parse_json_str(hdr, i);
                    continue;
                }
                if (hdr[i] == '{')
                    ++depth;
                else if (hdr[i] == '}')
                    --depth;
                ++i;
            } while (depth > 0);
        } else {
            if (seen.count(key) || !exp.count(key))
                throw std::runtime_error("unexpected PEFT tensor: " + key);
            seen[key] = true;
            // Parse {"dtype":"F32","shape":[R,C],"data_offsets":[a,b]}
            skip_ws(hdr, i);
            if (i >= hdr.size() || hdr[i++] != '{')
                throw std::runtime_error("expected tensor metadata object");
            std::string dtype;
            std::vector<uint64_t> shp, offs;
            while (true) {
                skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == '}') {
                    ++i;
                    break;
                }
                std::string fk = parse_json_str(hdr, i);
                skip_ws(hdr, i);
                if (i >= hdr.size() || hdr[i++] != ':')
                    throw std::runtime_error("expected ':'");
                skip_ws(hdr, i);
                if (fk != "dtype" && fk != "shape" && fk != "data_offsets")
                    throw std::runtime_error("unexpected tensor field: " + fk);
                if (fk == "dtype") {
                    dtype = parse_json_str(hdr, i);
                } else if (fk == "shape" || fk == "data_offsets") {
                    if (i >= hdr.size())
                        throw std::runtime_error("unexpected end of safetensors header");
                    if (hdr[i++] != '[')
                        throw std::runtime_error("expected '['");
                    std::vector<uint64_t> nums;
                    while (true) {
                        skip_ws(hdr, i);
                        if (i >= hdr.size())
                            throw std::runtime_error("unexpected end of safetensors header");
                        if (hdr[i] == ']') {
                            ++i;
                            break;
                        }
                        if (hdr[i] < '0' || hdr[i] > '9')
                            throw std::runtime_error("expected uint in safetensors JSON");
                        errno = 0;
                        char *endp = nullptr;
                        uint64_t v = std::strtoull(hdr.c_str() + i, &endp, 10);
                        if (errno == ERANGE || endp == hdr.c_str() + i)
                            throw std::runtime_error("expected uint in safetensors JSON");
                        i = size_t(endp - hdr.c_str());
                        nums.push_back(v);
                        skip_ws(hdr, i);
                        if (i < hdr.size() && hdr[i] == ',')
                            ++i;
                    }
                    if (fk == "shape")
                        shp = std::move(nums);
                    else
                        offs = std::move(nums);
                }
                skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == ',')
                    ++i;
            }
            if (dtype != "F32" || shp.size() != 2 || offs.size() != 2 ||
                std::pair<uint64_t, uint64_t>{shp[0], shp[1]} != exp[key] ||
                offs[1] <= offs[0] || offs[1] - offs[0] != shp[0] * shp[1] * 4ULL)
                throw std::runtime_error("PEFT tensor spec mismatch: " + key);
            entries.push_back(SfEntry{key, shp[0], shp[1], offs[0], offs[1]});
        }
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == ',')
            ++i;
    }
    if (seen.size() != exp.size())
        throw std::runtime_error("missing PEFT tensors");
    std::sort(entries.begin(), entries.end(),
              [](const SfEntry &a, const SfEntry &b) { return a.o0 < b.o0; });

    ParsedLoraHost out;
    out.name = name;
    out.revision = rev;
    out.sha256 = sha;
    out.rank = 8;
    out.alpha = 8.0f;
    out.has_embed = false;

    uint64_t prev = 0;
    for (const auto &e : entries) {
        if (e.o0 != prev || data_start + e.o1 > len)
            throw std::runtime_error("invalid PEFT tensor offset: " + e.key);
        prev = e.o1;
        ParsedLoraTensor t;
        t.name = e.key;
        t.shape = {e.r, e.c};
        size_t cnt = size_t(e.r * e.c);
        t.data.resize(cnt);
        std::memcpy(t.data.data(), data + data_start + e.o0, size_t(e.o1 - e.o0));
        for (float v : t.data) {
            if (!std::isfinite(v))
                throw std::runtime_error("non-finite weight in PEFT tensor: " + e.key);
        }
        out.tensors.emplace(e.key, std::move(t));
    }
    if (data_start + prev != len)
        throw std::runtime_error("unexpected trailing bytes in PEFT safetensors");
    return out;
}

} // namespace detail_lora

inline ParsedLoraHost load_lora_host(const std::filesystem::path &adapters_root,
                                     const std::string &name) {
    const LoraPinSpec *pin = find_lora_pin(name);
    if (!pin)
        throw std::invalid_argument("unknown pinned adapter: " + name);
    std::filesystem::path dir = adapters_root / name;
    auto w_bytes = detail_lora::read_exact_verified(dir / pin->weights_file, pin->weights_bytes,
                                                    pin->weights_sha256);
    ParsedLoraHost out;
    if (name == "meepen") {
        auto cfg_bytes = detail_lora::read_exact_verified(dir / pin->config_file, pin->config_bytes,
                                                          pin->config_sha256);
        std::string cfg_str(cfg_bytes.begin(), cfg_bytes.end());
        out = detail_lora::parse_peft_bytes(w_bytes.data(), w_bytes.size(), cfg_str, name,
                                            pin->revision, pin->weights_sha256);
    } else {
        out = detail_lora::parse_gguf_bytes(w_bytes.data(), w_bytes.size(), name, pin->revision,
                                            pin->weights_sha256, pin->rank, pin->has_embed,
                                            pin->alpha_key);
    }
    if (pin->expected_alpha >= 0.0f && std::fabs(out.alpha - pin->expected_alpha) > 1e-6f)
        throw std::runtime_error("LoRA alpha mismatch for " + name);
    return out;
}

#ifdef __HIPCC__

class LoraAdapter {
public:
    static constexpr int kLayers = 52;
    static constexpr int kHidden = 6656;
    static constexpr int kORows = 4096;
    static constexpr int kDownRows = 19968;
    static constexpr int kVocab = 202048;

    LoraAdapter(const std::filesystem::path &adapters_root, const std::string &name,
                hipStream_t stream) {
        auto t0 = std::chrono::steady_clock::now();
        ParsedLoraHost host = load_lora_host(adapters_root, name);

        name_ = host.name;
        revision_ = host.revision;
        sha256_ = host.sha256;
        rank_ = host.rank;
        alpha_ = host.alpha;
        has_embed_ = host.has_embed;

        // Pre-transpose B matrices [rows, rank] -> [rank, rows] for coalesced GPU reads.
        auto transpose_b = [](const ParsedLoraTensor &t) {
            uint64_t rows = t.shape[0], cols = t.shape[1];
            std::vector<float> tr(t.data.size());
            for (uint64_t r = 0; r < rows; ++r)
                for (uint64_t c = 0; c < cols; ++c)
                    tr[c * rows + r] = t.data[r * cols + c];
            return tr;
        };

        struct UploadSlice {
            size_t off;
            std::vector<float> data;
            const float **ptr_slot;
        };
        std::vector<UploadSlice> slices;
        size_t cursor = 0;
        auto align_256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
        auto add_slice = [&](std::vector<float> vec, const float **slot) {
            cursor = align_256(cursor);
            size_t bytes = vec.size() * sizeof(float);
            slices.push_back(UploadSlice{cursor, std::move(vec), slot});
            cursor += bytes;
        };

        for (int i = 0; i < kLayers; ++i) {
            std::string oa_k, ob_k, da_k, db_k;
            if (name == "meepen") {
                std::string pfx = "base_model.model.model.language_model.layers." +
                                  std::to_string(i) + ".";
                oa_k = pfx + "self_attn.o_proj.lora_A.weight";
                ob_k = pfx + "self_attn.o_proj.lora_B.weight";
                da_k = pfx + "mlp.down_proj.lora_A.weight";
                db_k = pfx + "mlp.down_proj.lora_B.weight";
            } else {
                oa_k = "blk." + std::to_string(i) + ".attn_output.weight.lora_a";
                ob_k = "blk." + std::to_string(i) + ".attn_output.weight.lora_b";
                da_k = "blk." + std::to_string(i) + ".ffn_down.weight.lora_a";
                db_k = "blk." + std::to_string(i) + ".ffn_down.weight.lora_b";
            }
            add_slice(host.tensors.at(oa_k).data, &o_a_[size_t(i)]);
            add_slice(transpose_b(host.tensors.at(ob_k)), &o_b_t_[size_t(i)]);
            add_slice(host.tensors.at(da_k).data, &down_a_[size_t(i)]);
            add_slice(transpose_b(host.tensors.at(db_k)), &down_b_t_[size_t(i)]);
        }
        if (has_embed_) {
            add_slice(host.tensors.at("token_embd.weight.lora_a").data, &embed_a_);
            add_slice(transpose_b(host.tensors.at("token_embd.weight.lora_b")), &embed_b_t_);
        }

        vram_bytes_ = align_256(cursor);
        d_weights_.allocate(vram_bytes_);
        auto *base = static_cast<uint8_t *>(d_weights_.ptr);
        for (const auto &s : slices) {
            *s.ptr_slot = reinterpret_cast<const float *>(base + s.off);
            HIP(hipMemcpyAsync(base + s.off, s.data.data(), s.data.size() * sizeof(float),
                               hipMemcpyHostToDevice, stream));
        }
        HIP(hipStreamSynchronize(stream));
        auto t1 = std::chrono::steady_clock::now();
        load_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    LoraAdapter(const LoraAdapter &) = delete;
    LoraAdapter &operator=(const LoraAdapter &) = delete;

    const std::string &name() const { return name_; }
    const std::string &revision() const { return revision_; }
    const std::string &sha256() const { return sha256_; }
    int rank() const { return rank_; }
    float alpha() const { return alpha_; }
    bool has_embed() const { return has_embed_; }
    size_t vram_bytes() const { return vram_bytes_; }
    double load_ms() const { return load_ms_; }
    const float *embed_a() const { return embed_a_; }
    const float *embed_b_t() const { return embed_b_t_; }
    const float *o_a(int layer) const { return o_a_[size_t(layer)]; }
    const float *o_b_t(int layer) const { return o_b_t_[size_t(layer)]; }
    const float *down_a(int layer) const { return down_a_[size_t(layer)]; }
    const float *down_b_t(int layer) const { return down_b_t_[size_t(layer)]; }

private:
    std::string name_, revision_, sha256_;
    int rank_ = 0;
    float alpha_ = 0.0f;
    bool has_embed_ = false;
    size_t vram_bytes_ = 0;
    double load_ms_ = 0.0;
    Buffer d_weights_;
    const float *embed_a_ = nullptr;
    const float *embed_b_t_ = nullptr;
    std::array<const float *, kLayers> o_a_{};
    std::array<const float *, kLayers> o_b_t_{};
    std::array<const float *, kLayers> down_a_{};
    std::array<const float *, kLayers> down_b_t_{};
};

#endif // __HIPCC__

} // namespace muse
