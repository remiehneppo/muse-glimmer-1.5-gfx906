#include "lora.hpp"
#include <cassert>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <vector>

namespace {
using namespace muse;

template <class Fn> bool expect_throws(Fn &&fn) {
    try {
        fn();
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

void push_u32(std::vector<uint8_t> &buf, uint32_t v) {
    for (int i = 0; i < 4; ++i)
        buf.push_back(uint8_t((v >> (8 * i)) & 0xFF));
}
void push_u64(std::vector<uint8_t> &buf, uint64_t v) {
    for (int i = 0; i < 8; ++i)
        buf.push_back(uint8_t((v >> (8 * i)) & 0xFF));
}
} // namespace

int main() {
    // 1. Scale formula tests matching tools/adapters.py::coefficient
    assert(std::fabs(lora_effective_scale(1.0f, 1, 0.75f) - 0.75f) < 1e-7f);
    assert(std::fabs(lora_effective_scale(0.0f, 2, 0.75f) - 0.75f) < 1e-7f);
    assert(std::fabs(lora_effective_scale(8.0f, 8, 0.75f) - 0.75f) < 1e-7f);
    assert(std::fabs(lora_effective_scale(16.0f, 8, 0.5f) - 1.0f) < 1e-7f);
    assert(lora_effective_scale(8.0f, 8, 0.0f) == 0.0f);
    assert(expect_throws([] { lora_effective_scale(1.0f, 0, 1.0f); }));
    assert(expect_throws([] { lora_effective_scale(1.0f, 1, std::numeric_limits<float>::quiet_NaN()); }));
    assert(expect_throws([] { lora_effective_scale(3.4e38f, 1, 10.0f); }));

    // 2. Unknown adapter rejected cleanly
    assert(find_lora_pin("nonexistent") == nullptr);
    assert(expect_throws([] { (void)load_lora_host(".local/adapters", "nonexistent"); }));

    // 3. Strict GGUF parser rejections
    {
        std::vector<uint8_t> bad_magic{'B', 'A', 'D', '!'};
        assert(expect_throws([&] {
            detail_lora::parse_gguf_bytes(bad_magic.data(), bad_magic.size(), "mrfakename", "rev",
                                          "sha", 2, false, "adapter.lora.alpha");
        }));

        // Build minimal header claiming wrong tensor count -> rejected
        std::vector<uint8_t> bad_cnt{'G', 'G', 'U', 'F'};
        push_u32(bad_cnt, 3);
        push_u64(bad_cnt, 1); // expects 208
        push_u64(bad_cnt, 0);
        assert(expect_throws([&] {
            detail_lora::parse_gguf_bytes(bad_cnt.data(), bad_cnt.size(), "mrfakename", "rev",
                                          "sha", 2, false, "adapter.lora.alpha");
        }));
    }

    // 4. Strict PEFT parser rejections
    {
        std::string bad_cfg = "{\"base_model_name_or_path\": \"wrong\"}";
        std::vector<uint8_t> dummy(64, 0);
        assert(expect_throws([&] {
            detail_lora::parse_peft_bytes(dummy.data(), dummy.size(), bad_cfg, "meepen", "rev",
                                          "sha");
        }));
    }

    // 4b. Truncated/unknown-field PEFT safetensors headers throw std::runtime_error.
    {
        const std::string cfg =
            R"({"base_model_name_or_path": "meta-models/Muse-Glimmer-1.5-30B", "peft_type": "LORA", "bias": "none", "use_dora": false, "use_rslora": false, "fan_in_fan_out": false, "lora_alpha": 8, "r": 8, "target_modules": ["o_proj", "down_proj"]})";
        auto make_bytes = [](const std::string &hdr) {
            std::vector<uint8_t> b;
            push_u64(b, hdr.size());
            b.insert(b.end(), hdr.begin(), hdr.end());
            return b;
        };
        auto throws_runtime = [&](std::vector<uint8_t> &b) {
            try {
                (void)detail_lora::parse_peft_bytes(b.data(), b.size(), cfg, "meepen", "rev", "sha");
            } catch (const std::runtime_error &) {
                return true;
            }
            return false;
        };
        // Missing ']' in shape: header ends inside the array parser.
        auto truncated = make_bytes(R"({"base_model.model.model.language_model.layers.0.self_attn.o_proj.lora_A.weight": {"dtype": "F32", "shape": [8, 4096)" );
        assert(throws_runtime(truncated));
        // Unknown tensor field rejected.
        auto unknown = make_bytes(R"({"base_model.model.model.language_model.layers.0.self_attn.o_proj.lora_A.weight": {"dtype": "F32", "bogus": 1, "shape": [8, 4096], "data_offsets": [0, 32768]}})" );
        assert(throws_runtime(unknown));
    }

    // 5. Real pinned adapters verification when downloaded in .local/adapters
    std::filesystem::path adir(".local/adapters");
    if (std::filesystem::exists(adir / "AtomicChat") &&
        std::filesystem::exists(adir / "mrfakename") && std::filesystem::exists(adir / "meepen")) {
        auto a1 = load_lora_host(adir, "AtomicChat");
        assert(a1.rank == 1 && a1.alpha == 1.0f && a1.has_embed && a1.tensors.size() == 210);
        auto a2 = load_lora_host(adir, "mrfakename");
        assert(a2.rank == 2 && a2.alpha == 0.0f && !a2.has_embed && a2.tensors.size() == 208);
        auto a3 = load_lora_host(adir, "meepen");
        assert(a3.rank == 8 && a3.alpha == 8.0f && !a3.has_embed && a3.tensors.size() == 208);
        std::cout << "verified all 3 pinned adapters on host (SHA-256 + schema + shapes)\n";
    }

    std::cout << "lora host tests PASS\n";
    return 0;
}
