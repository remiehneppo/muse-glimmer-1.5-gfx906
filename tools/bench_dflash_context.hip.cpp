// Replay the same real prefix and sampling seed across target and DFlash modes.
#include "engine.hpp"
#include <fstream>
#include <iostream>

using namespace muse;

int main(int argc, char **argv) try {
    if (argc < 4)
        throw std::invalid_argument("expected MODEL_DIR PROMPT.ids LENGTH [LENGTH ...]");
    const std::filesystem::path root(argv[1]);
    std::ifstream input(argv[2]);
    std::string line;
    if (!std::getline(input, line))
        throw std::invalid_argument("missing comma-separated prompt IDs");
    const auto ids = parse_ids(line);
    constexpr int capacity = 262656, limit = 128;
    MuseEngine engine(root / "glimmer-target.mi50", capacity, 512, false, KvMode::GlobalQ4,
                      true, false, 2ULL << 30);
    LoraAdapter adapter(root / "adapters", "mrfakename", engine.stream_handle());
    engine.set_lora(&adapter, .75f);
    DFlashDrafter draft(root / "glimmer-assistant.mi50", engine.embed_codes(), engine.embed_meta(),
                        engine.lm_head_codes(), engine.lm_head_meta(), engine.stream_handle(), false);
    auto transfer = engine.transfer(0);
    transfer.attach_assistant(draft.kv_cache_dev(), draft.kv_cache_bytes());
    const SamplerConfig sampler{1.f, 64, .95f, 906};
    const auto key = engine.prefix_key();
    for (int arg = 3; arg < argc; ++arg) {
        int n = std::stoi(argv[arg]);
        if (n <= engine.prefix_position() || n > capacity - limit || n % 512 || size_t(n) > ids.size())
            throw std::invalid_argument("expected increasing multiples of 512 within the prompt");
        auto prompt = std::span(ids).first(n);
        RunStats prefill{};
        engine.generate_speculative(&draft, prompt, 1, 4, sampler,
            {.sampling = DraftSampling::Probabilistic, .record_gpu_events = false,
             .window_prefill = true}, nullptr, &prefill);
        engine.reset_sampler();
        SessionCache cache(0, 1, 512, 1, false, transfer.vram_capacity());
        cache.save("bench", "session", key, engine.snapshot(&draft, &transfer), transfer);
        auto restore = [&] {
            auto hit = cache.restore("bench", key, prompt, transfer, "session");
            if (!hit || hit->prefix.position() != n)
                throw std::runtime_error("missing prefix");
            engine.restore_snapshot(*hit, &draft, &transfer);
            if (draft.ctx_len() != n)
                throw std::runtime_error("missing assistant KV");
        };
        std::vector<int> reference;
        for (auto mode : {DraftSampling::Off, DraftSampling::Greedy, DraftSampling::Probabilistic,
                          DraftSampling::Auto}) {
            restore();
            RunStats run{};
            DFlashStats stats{};
            bool automatic = mode == DraftSampling::Auto;
            auto output = mode == DraftSampling::Off
                ? engine.generate_tokens(prompt, limit, sampler, &run)
                : engine.generate_speculative(&draft, prompt, limit, automatic ? 16 : 4, sampler,
                      {.sampling = mode, .adaptive_block = automatic, .record_gpu_events = false},
                      &stats, &run);
            if (mode == DraftSampling::Off)
                reference = output;
            if (run.prefill_tokens_run || (mode == DraftSampling::Greedy && output != reference))
                throw std::runtime_error("prefix reuse or Sample-and-Match parity failure");
            const char *name = mode == DraftSampling::Off ? "target" :
                mode == DraftSampling::Greedy ? "greedy" : automatic ? "auto" : "probabilistic";
            std::cout << "{\"prefix\":" << n << ",\"arm\":\"" << name
                      << "\",\"suffix_prefill_ms\":" << prefill.ttft_ms
                      << ",\"tokens\":" << output.size() << ",\"decode_tok_s\":" << run.decode_tok_s
                      << ",\"decode_ms\":" << run.decode_ms << ",\"same_ids\":"
                      << (reference == output ? "true" : "false");
            if (mode != DraftSampling::Off)
                std::cout << speculation_json(stats);
            std::cout << "}" << std::endl;
        }
        restore();
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
