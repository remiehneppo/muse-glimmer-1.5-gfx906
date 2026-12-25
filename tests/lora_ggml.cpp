// Optional independent GGUF oracle. Build against the pinned llama.cpp checkout.
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama-adapter.h"
#include <array>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char **argv) try {
    if (argc != 2) throw std::invalid_argument("expected adapter.gguf");
    ggml_context *weights = nullptr;
    gguf_context *file = gguf_init_from_file(argv[1], {false, &weights});
    if (!file || !weights) throw std::runtime_error("invalid GGUF");
    auto key = gguf_find_key(file, "adapter.lora.alpha");
    float alpha = key < 0 ? 0.f : gguf_get_val_f32(file, key);
    auto run = [&](const std::string &name, bool embedding) {
        auto *a = ggml_get_tensor(weights, (name + ".lora_a").c_str());
        auto *b = ggml_get_tensor(weights, (name + ".lora_b").c_str());
        if (!a || !b) throw std::runtime_error("missing LoRA pair");
        llama_adapter_lora_weight pair(a,b);
        ggml_context *ctx = ggml_init({8 << 20, nullptr, false});
        if (!ctx) throw std::runtime_error("cannot allocate oracle");
        auto *graph = ggml_new_graph(ctx);
        ggml_tensor *low;
        if (embedding) {
            std::array<int32_t,4> ids{0,202047,7,0};
            auto *idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ids.size());
            std::copy(ids.begin(), ids.end(), static_cast<int32_t *>(idx->data));
            low = ggml_get_rows(ctx, a, idx);
        } else {
            auto *x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, a->ne[0]);
            for (int i = 0; i < a->ne[0]; ++i)
                static_cast<float *>(x->data)[i] = ((i * 37 % 251) - 125) / 128.f;
            low = ggml_mul_mat(ctx, a, x);
        }
        auto *result = ggml_scale(ctx, ggml_mul_mat(ctx, b, low), pair.get_scale(alpha, 0.75f));
        ggml_build_forward_expand(graph, result);
        if (ggml_graph_compute_with_ctx(ctx, graph, 1) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("GGML calculation failed");
        std::cout.write(static_cast<const char *>(result->data), ggml_nbytes(result));
        ggml_free(ctx);
    };
    for (int layer = 0; layer < 52; ++layer)
        for (auto op : {"attn_output", "ffn_down"})
            run("blk." + std::to_string(layer) + "." + op + ".weight", false);
    if (ggml_get_tensor(weights, "token_embd.weight.lora_a")) run("token_embd.weight", true);
    ggml_free(weights);
    gguf_free(file);
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
