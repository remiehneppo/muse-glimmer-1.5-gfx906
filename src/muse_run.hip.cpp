#include "bench_stats.hpp"
#include "engine.hpp"
#include "verify_cache.hpp"
#include <algorithm>
#include <cmath>
#include <csignal>
#include <cerrno>
#include <cstdio>
#include <poll.h>
#include <signal.h>
#include <unistd.h>
#include <cstdint>
#include <cstdlib>
#include <climits>
#include <pthread.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace {
using namespace muse;
volatile std::sig_atomic_t cancelled = 0;

void validate_prompt_name(const std::string &name) {
    if (name.empty() || name == "." || name == ".." ||
        name.find("..") != std::string::npos) {
        throw std::invalid_argument("invalid prompt name: " + name);
    }
    for (unsigned char c : name) {
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
              c == '.' || c == '_' || c == '-')) {
            throw std::invalid_argument("invalid prompt name: " + name);
        }
    }
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        switch (c) {
        case '\\': out += "\\\\"; break;
        case '"': out += "\\\""; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            } else {
                out += static_cast<char>(c);
            }
            break;
        }
    }
    return out;
}

KvMode parse_kv_mode(const std::string &s) {
    if (s == "fp16")
        return KvMode::Fp16;
    if (s == "q4")
        return KvMode::GlobalQ4;
    throw std::invalid_argument("unknown kv-mode: " + s);
}

int parse_strict_int_base0(const std::string &s, const char *label) {
    if (s.empty()) throw std::invalid_argument(std::string("invalid ") + label);
    char *end = nullptr; errno = 0;
    long v = std::strtol(s.c_str(), &end, 0);
    if (errno == ERANGE || end != s.c_str() + s.size() || v < INT_MIN || v > INT_MAX)
        throw std::invalid_argument(std::string("invalid ") + label + ": " + s);
    return int(v);
}

std::vector<std::pair<std::string, std::vector<int>>>
parse_named_prompts(const std::string &spec) {
    std::vector<std::pair<std::string, std::vector<int>>> out;
    std::stringstream ss(spec);
    std::string part;
    while (std::getline(ss, part, ';')) {
        if (part.empty())
            continue;
        auto colon = part.find(':');
        if (colon == std::string::npos || colon == 0)
            throw std::invalid_argument("invalid --eval-prompts entry: " + part);
        std::string name = part.substr(0, colon);
        validate_prompt_name(name);
        out.emplace_back(std::move(name), parse_ids(part.substr(colon + 1)));
    }
    if (out.empty())
        throw std::invalid_argument("empty --eval-prompts specification");
    return out;
}

void print_lora_bench_run_json(std::ostream &os, const char *aname, int rank, double load_ms,
                               size_t ad_bytes, double sw_ms, const RunStats &st,
                               const std::vector<int> &o) {
    os << "{\"adapter\":\"" << json_escape(aname) << "\",\"rank\":" << rank << ",\"load_ms\":" << load_ms
       << ",\"adapter_vram_mib\":" << (double(ad_bytes) / (1024.0 * 1024.0))
       << ",\"switch_ms\":" << sw_ms << ",\"ttft_ms\":" << st.ttft_ms
       << ",\"prefill_tok_s\":" << st.prefill_tok_s << ",\"decode_tok_s\":" << st.decode_tok_s
       << ",\"decode_p50_ms\":" << st.decode_p50_ms << ",\"decode_p95_ms\":" << st.decode_p95_ms
       << ",\"peak_vram_mib\":" << (st.peak_vram_bytes >> 20)
       << ",\"total_vram_mib\":" << (st.total_vram_bytes >> 20) << ",\"out_ids\":[";
    for (size_t i = 0; i < o.size(); ++i)
        os << (i ? "," : "") << o[i];
    os << "]}";
}

void write_bin(const std::filesystem::path &p, const std::vector<float> &v) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f)
        throw std::runtime_error("cannot write " + p.string());
    f.write(reinterpret_cast<const char *>(v.data()),
            static_cast<std::streamsize>(v.size() * sizeof(float)));
    if (!f)
        throw std::runtime_error("failed writing " + p.string());
}

std::vector<int> make_repeated_prompt(const std::vector<int> &seed_ids, size_t target_len) {
    std::vector<int> out;
    out.reserve(target_len);
    out.push_back(seed_ids.front());
    size_t i = 1;
    while (out.size() < target_len) {
        int tok = seed_ids[i % seed_ids.size()];
        if (tok == eos || tok == eot)
            tok = 101 + int(out.size() % 97);
        out.push_back(tok);
        ++i;
    }
    return out;
}

std::vector<std::tuple<std::string, int, std::vector<int>>>
parse_prompts_file(const std::string &path) {
    std::ifstream f(path);
    if (!f)
        throw std::runtime_error("cannot open --eval-prompts-file: " + path);
    std::vector<std::tuple<std::string, int, std::vector<int>>> out;
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        auto first = line.find_first_not_of(" \t");
        if (first == std::string::npos || line[first] == '#')
            continue;
        auto c1 = line.find(':', first);
        if (c1 == std::string::npos || c1 == first)
            throw std::invalid_argument("invalid prompt line (expected name:prefix_len:ids): " +
                                        line);
        auto c2 = line.find(':', c1 + 1);
        if (c2 == std::string::npos || c2 == c1 + 1)
            throw std::invalid_argument("invalid prompt line (missing prefix_len): " + line);
        std::string name = line.substr(first, c1 - first);
        validate_prompt_name(name);
        int prefix_len = parse_strict_int(line.substr(c1 + 1, c2 - c1 - 1), "prefix_len");
        auto ids = parse_ids(line.substr(c2 + 1));
        out.emplace_back(std::move(name), prefix_len, std::move(ids));
    }
    if (out.empty())
        throw std::invalid_argument("empty --eval-prompts-file: " + path);
    return out;
}

void print_dflash_stats_json(std::ostream &os, const DFlashStats &st, std::optional<bool> greedy_exact) {
    os << std::fixed << std::setprecision(2)
       << "{\"block_size\":" << st.block_size << speculation_json(st)
       << ",\"prompt_tokens\":" << st.prompt_tokens
       << ",\"generated_tokens\":" << st.generated_tokens
       << ",\"cycles\":" << st.cycles
       << ",\"total_proposed\":" << st.total_proposed
       << ",\"total_accepted_drafts\":" << st.total_accepted_drafts
       << ",\"accept_rate\":" << st.accept_rate
       << ",\"mean_tokens_per_cycle\":" << st.mean_tokens_per_cycle
       << ",\"prefill_ms\":" << st.prefill_ms
       << ",\"decode_ms\":" << st.decode_ms
       << ",\"decode_tok_s\":" << st.decode_tok_s
       << ",\"cycle_p50_ms\":" << st.cycle_p50_ms
       << ",\"cycle_p95_ms\":" << st.cycle_p95_ms
       << ",\"draft_commit_ms\":" << st.draft_commit_ms
       << ",\"draft_fwd_ms\":" << st.draft_fwd_ms
       << ",\"draft_head_ms\":" << st.draft_head_ms
       << ",\"draft_selector_ms\":" << st.draft_selector_ms
       << ",\"target_verify_ms\":" << st.target_verify_ms
       << ",\"rollback_ms\":" << st.rollback_ms
       << ",\"bypass_steps\":" << st.bypass_steps
       << ",\"block_transitions\":" << st.block_transitions
       << ",\"peak_vram_mib\":" << (st.peak_vram_bytes >> 20)
       << ",\"greedy_exact_match\":" << (!greedy_exact ? "null" : *greedy_exact ? "true" : "false") << "}";
}
} // namespace

int main(int argc, char **argv) {
    try {
        std::string model_path;
        std::string assistant_path, vision_path;
        bool vision_a8 = false;
        std::string adapter_name;
        std::string adapters_dir = ".local/adapters";
        std::string mode_str = "grouped";
        std::string kv_mode_str = "q4";
        std::string ids_str;
        std::string dump_dir;
        std::string dump_dflash_dir;
        std::string eval_lora_dir;
        std::string eval_prompts_str;
        std::string eval_decode_logits_dir;
        int eval_verify_block = 1;
        std::string eval_prompts_file;
        bool startup_breakdown = false;
        bool direct_io = false;
        DraftSampling draft_sampling = DraftSampling::Off;
        int draft_block = 16;
        bool draft_adaptive = false;
        bool tail_checkpoint = false;
        bool trace_layers = false;
        bool profile_draft = false;
        bool prompt_lookup = false, cost_policy = false, agent_checkpoints = false;
        bool draft_block_set = false;
        int max_tokens = 32;
        int capacity = 8192;
        int chunk = 128;
        int probe_pos = -1;
        bool probe_prefill = false, probe_generation = false;
        std::optional<float> requested_temp;
        int top_k = 64;
        float top_p = 0.95f;
        float adapter_strength = 1.0f;
        uint64_t seed = 906;
        bool verify_chunking = false;
        bool verify_sha = false;
        bool bench = false;
        bool test_prefix_reuse = false;
        bool test_graph = false;
        bool test_dflash = false;
        bool bench_dflash = false;
        bool test_lora = false;
        bool bench_lora = false;
        bool vram_matrix = false;
        bool serve = false, lz4=false;
        int verify_cache_tokens = 0;
        bool synthetic_cache = false;
        int ram_mib = 0, vram_mib = 0, batch_slots = 1, max_sessions = 32, block_tokens = 512,
            checkpoint_tokens = 4096, min_tokens = 512;
        bool warmup = false;
        bool profile_decode = false;
        bool no_graph = false;
        bool adaptive_split_k = false;
        bool qk_int8 = false;
        std::optional<int> sparse_audit_pos;
        bool sparse_prefill_set = false;
        int sparse_prefill = 0, sparse_rows = 4, sparse_dense_mask = 0;
        bool sparse_adaptive = false;
        int inv_shift = kInvShiftDefault;
        bool inv_compact = false, fuse_gate_up = false;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            auto need = [&](const char *flag) -> std::string {
                if (i + 1 >= argc)
                    throw std::invalid_argument(std::string("missing value for ") + flag);
                return argv[++i];
            };
            if (arg == "--kv-cache-ram-mib")
                ram_mib = parse_strict_int(need(arg.c_str()), arg.c_str());
            else if (arg == "--kv-cache-vram-mib")
                vram_mib = parse_strict_int(need(arg.c_str()), arg.c_str());
            else if (arg == "--batch-slots")
                batch_slots = parse_strict_int(need(arg.c_str()), arg.c_str());
            else if (arg == "--kv-cache-max-sessions")
                max_sessions = parse_strict_int(need(arg.c_str()), arg.c_str());
            else if (arg == "--kv-cache-block-tokens")
                block_tokens = parse_strict_int(need(arg.c_str()), arg.c_str());
            else if (arg == "--kv-cache-checkpoint-tokens")
                checkpoint_tokens = parse_strict_int(need(arg.c_str()), arg.c_str());
            else if (arg == "--kv-cache-min-tokens")
                min_tokens = parse_strict_int(need(arg.c_str()), arg.c_str());
            else if (arg == "--kv-cache-policy") {
                if (need(arg.c_str()) != "lru")
                    throw std::invalid_argument("expected lru");
            } else if (arg == "--kv-cache-compression") {
                auto codec = need(arg.c_str());
                if (codec != "lz4" && codec != "native")
                    throw std::invalid_argument("expected native or lz4");
                lz4 = codec == "lz4";
            } else if (arg == "--model")
                model_path = need("--model");
            else if (arg == "--prompt-lookup")
                prompt_lookup = true;
            else if (arg == "--kv-cache-tail-checkpoint")
                tail_checkpoint = true;
            else if (arg == "--agent-checkpoints")
                agent_checkpoints = true;
            else if (arg == "--trace")
                trace_layers = true;
            else if (arg == "--profile-draft")
                profile_draft = true;
            else if (arg == "--draft-policy") {
                if (need("--draft-policy") != std::string("cost"))
                    throw std::invalid_argument("expected --draft-policy cost");
                cost_policy = true;
            } else if (arg == "--assistant")
                assistant_path = need("--assistant");
            else if (arg == "--vision-a8")
                vision_a8 = true;
            else if (arg == "--vision")
                vision_path = need("--vision");
            else if (arg == "--adapter")
                adapter_name = need("--adapter");
            else if (arg == "--adapters-dir")
                adapters_dir = need("--adapters-dir");
            else if (arg == "--adapter-strength")
                adapter_strength = parse_strict_float(need("--adapter-strength"), "--adapter-strength");
            else if (arg == "--spec-draft-sampling")
                draft_sampling = parse_draft_sampling(need("--spec-draft-sampling"));
            else if (arg == "--draft-block") {
                std::string val = need("--draft-block");
                draft_block_set = true;
                if (val == "adaptive" || val == "0") {
                    draft_block = 16;
                    draft_adaptive = true;
                } else {
                    draft_block = parse_strict_int(val, "--draft-block");
                    draft_adaptive = false;
                }
            }
            else if (arg == "--mode")
                mode_str = need("--mode");
            else if (arg == "--kv-mode")
                kv_mode_str = need("--kv-mode");
            else if (arg == "--ids-file") {
                std::ifstream input(need("--ids-file"));
                if (!std::getline(input, ids_str))
                    throw std::invalid_argument("cannot read prompt IDs");
            } else if (arg == "--ids")
                ids_str = need("--ids");
            else if (arg == "--max-tokens")
                max_tokens = parse_strict_int(need("--max-tokens"), "--max-tokens");
            else if (arg == "--capacity")
                capacity = parse_strict_int(need("--capacity"), "--capacity");
            else if (arg == "--chunk")
                chunk = parse_strict_int(need("--chunk"), "--chunk");
            else if (arg == "--probe-generation")
                probe_generation = true;
            else if (arg == "--probe-prefill")
                probe_prefill = true;
            else if (arg == "--probe-pos")
                probe_pos = parse_strict_int(need("--probe-pos"), "--probe-pos");
            else if (arg == "--temp")
                requested_temp = parse_strict_float(need("--temp"), "--temp");
            else if (arg == "--top-k")
                top_k = parse_strict_int(need("--top-k"), "--top-k");
            else if (arg == "--top-p")
                top_p = parse_strict_float(need("--top-p"), "--top-p");
            else if (arg == "--seed")
                seed = parse_strict_u64(need("--seed"), "--seed");
            else if (arg == "--dump-dir")
                dump_dir = need("--dump-dir");
            else if (arg == "--dump-dflash-trace")
                dump_dflash_dir = need("--dump-dflash-trace");
            else if (arg == "--eval-lora")
                eval_lora_dir = need("--eval-lora");
            else if (arg == "--eval-prompts")
                eval_prompts_str = need("--eval-prompts");
            else if (arg == "--eval-decode-logits")
                eval_decode_logits_dir = need("--eval-decode-logits");
            else if (arg == "--eval-verify-block")
                eval_verify_block = parse_strict_int(need("--eval-verify-block"), "eval-verify-block");
            else if (arg == "--eval-prompts-file")
                eval_prompts_file = need("--eval-prompts-file");
            else if (arg == "--startup-breakdown")
                startup_breakdown = true;
            else if (arg == "--direct-io")
                direct_io = true;
            else if (arg == "--verify-chunking")
                verify_chunking = true;
            else if (arg == "--verify-sha")
                verify_sha = true;
            else if (arg == "--bench")
                bench = true;
            else if (arg == "--test-prefix-reuse")
                test_prefix_reuse = true;
            else if (arg == "--test-graph")
                test_graph = true;
            else if (arg == "--test-dflash")
                test_dflash = true;
            else if (arg == "--bench-dflash")
                bench_dflash = true;
            else if (arg == "--test-lora")
                test_lora = true;
            else if (arg == "--bench-lora")
                bench_lora = true;
            else if (arg == "--vram-matrix")
                vram_matrix = true;
            else if (arg == "--synthetic-cache-prefix")
                synthetic_cache = true;
            else if (arg == "--verify-cache")
                verify_cache_tokens = parse_strict_int(need("--verify-cache"), "--verify-cache");
            else if (arg == "--serve")
                serve = true;
            else if (arg == "--warmup")
                warmup = true;
            else if (arg == "--profile-decode")
                profile_decode = true;
            else if (arg == "--adaptive-split-k")
                adaptive_split_k = true;
            else if (arg == "--qk-int8")
                qk_int8 = true;
            else if (arg == "--sparse-rows")
                sparse_rows = parse_strict_int(need("--sparse-rows"), "--sparse-rows");
            else if (arg == "--sparse-prefill") {
                auto value = need("--sparse-prefill");
                sparse_prefill_set = true;
                sparse_adaptive = value == "adaptive";
                sparse_prefill = sparse_adaptive ? 256 : parse_strict_int(value, "--sparse-prefill");
            } else if (arg == "--sparse-dense-mask")
                sparse_dense_mask = parse_strict_int_base0(need("--sparse-dense-mask"), "--sparse-dense-mask");
            else if (arg == "--audit-sparse-pos")
                sparse_audit_pos = parse_strict_int(need("--audit-sparse-pos"), "--audit-sparse-pos");
            else if (arg == "--fuse-gate-up")
                fuse_gate_up = true;
            else if (arg == "--inv-compact")
                inv_compact = true;
            else if (arg == "--inv-shift")
                inv_shift = parse_strict_int(need("--inv-shift"), "--inv-shift");
            else if (arg == "--no-graph")
                no_graph = true;
            else
                throw std::invalid_argument("unknown argument: " + arg);
        }

        if (draft_block_set && !draft_adaptive && draft_block != 4 && draft_block != 8 && draft_block != 16)
            throw std::invalid_argument("--draft-block must be adaptive, 4, 8, or 16");
        if (draft_block_set && !draft_adaptive && chunk > 0 && draft_block > chunk)
            throw std::invalid_argument("--draft-block must be <= --chunk");
        // Shared slot validation for native --serve and --vram-matrix.
        // S==1 is always allowed; S>1 requires serve mode, dense attention,
        // no prompt lookup, a positive L1 budget, and chunk >= 16 * slots.
        auto slots_serving_ok = [&](int slots, int eff_chunk, bool is_serve, int l1_mib) {
            return slots >= 1 && slots <= 3 && (slots == 1 ||
                (is_serve && l1_mib > 0 && !sparse_prefill && !prompt_lookup && eff_chunk >= 16 * slots));
        };
        if (vram_matrix) {
            if (vram_mib < 0 || batch_slots < 1 || batch_slots > 8)
                throw std::invalid_argument("invalid --kv-cache-vram-mib or --batch-slots");
            size_t free_vram = require_mi50();
            const size_t approx_weights = 14364950528ULL; // .mi50 v1 weights + FP32 norms
            std::cout << "{\"free_vram_mib\":" << (free_vram >> 20) << ",\"chunk\":" << chunk
                      << ",\"batch_slots\":" << batch_slots
                      << ",\"kv_cache_vram_mib\":" << vram_mib << ",\"entries\":[";
            bool first = true;
            for (int cap : {8192, 16384, 32768, 131072, 262144, 524288, 1048576}) {
                for (KvMode kvm : {KvMode::Fp16, KvMode::GlobalQ4}) {
                    auto create = (batch_slots <= 3 && vram_mib > 0)
                                      ? WorkspacePlan::create_serve : WorkspacePlan::create;
                    WorkspacePlan wp;
                    bool budget_ok = true;
                    try {
                        wp = create(Plan(cap, std::min(chunk, cap)),
                                                    approx_weights, kvm, 256ULL << 20, batch_slots,
                                                    size_t(vram_mib) << 20,
                                                    ExtraVramBudget{64ULL << 20, !assistant_path.empty() ? 1900ULL << 20 : 0, sparse_prefill > 0 ? align_up(SparseScratch::estimated_bytes(WorkspacePlan::kGlobalLayers), 256) : 0, !vision_path.empty() ? (2048ULL << 20) : 0, !adapter_name.empty() ? (64ULL << 20) : 0});
                    } catch (const std::invalid_argument &) {
                        budget_ok = false;
                        wp = WorkspacePlan::create(Plan(cap, std::min(chunk, cap)), approx_weights,
                                                   kvm, 256ULL << 20, batch_slots, 0);
                    }
                    bool theoretical_fits = budget_ok && wp.total_required_bytes() <= free_vram;
                    bool serving_supported = budget_ok &&
                        slots_serving_ok(batch_slots, std::min(chunk, cap), true, vram_mib);
                    bool fits = theoretical_fits && serving_supported;
                    if (!first)
                        std::cout << ",";
                    first = false;
                    std::cout << "{\"capacity\":" << cap << ",\"kv_mode\":\"" << kv_mode_name(kvm)
                              << "\",\"batch_slots\":" << wp.batch_slots
                              << ",\"weights_mib\":" << (wp.weights_bytes >> 20)
                              << ",\"kv_local_mib\":" << (wp.kv_local_bytes >> 20)
                              << ",\"kv_global_mib\":" << (wp.kv_global_bytes >> 20)
                              << ",\"kv_cache_vram_mib\":" << (wp.kv_cache_vram_bytes >> 20)
                              << ",\"scratch_mib\":" << (wp.scratch_bytes >> 20)
                              << ",\"extra_vram_mib\":" << (wp.extra_vram_bytes >> 20)
                              << ",\"headroom_mib\":" << (wp.headroom_bytes >> 20)
                              << ",\"total_required_mib\":" << (wp.total_required_bytes() >> 20)
                              << ",\"theoretical_fits\":" << (theoretical_fits ? "true" : "false")
                              << ",\"serving_supported\":" << (serving_supported ? "true" : "false")
                              << ",\"fits\":" << (fits ? "true" : "false") << "}";
                }
            }
            std::cout << "]}\n";
            return 0;
        }

        if (eval_verify_block != 1 && (eval_decode_logits_dir.empty() || serve ||
            (eval_verify_block != 4 && eval_verify_block != 8 && eval_verify_block != 16) ||
            eval_verify_block > chunk))
            throw std::invalid_argument("--eval-verify-block requires --eval-decode-logits and block 4, 8, or 16 within chunk");
        if (vision_a8 && (!adaptive_split_k || vision_path.empty() || !serve))
            throw std::invalid_argument("--vision-a8 requires --serve --vision and --adaptive-split-k");
        if (agent_checkpoints) {
            if (!serve || capacity < 512)
                throw std::invalid_argument("--agent-checkpoints requires --serve and capacity >= 512");
            chunk = 512;
            checkpoint_tokens = 512;
            if (!vram_mib && !ram_mib)
                vram_mib = 512;
        }
        if (tail_checkpoint && (!serve || (!ram_mib && !vram_mib)))
            throw std::invalid_argument("--kv-cache-tail-checkpoint requires --serve and a cache budget");
        if (profile_draft && assistant_path.empty())
            throw std::invalid_argument("--profile-draft requires --assistant");
        if (cost_policy && !prompt_lookup && assistant_path.empty())
            throw std::invalid_argument("cost policy requires a draft source");
        if ((prompt_lookup || cost_policy) && !adapter_name.empty())
            throw std::invalid_argument("speculation unavailable with adapters");
        if (ram_mib < 0 || vram_mib < 0 || max_sessions < 1 || block_tokens < 1 ||
            block_tokens > window || checkpoint_tokens < 1 || min_tokens < 1)
            throw std::invalid_argument("invalid KV cache settings");
        if (!slots_serving_ok(batch_slots, std::min(capacity, chunk), serve, vram_mib))
            throw std::invalid_argument("multi-slot requires --serve, 2..3 slots, dense attention, "
                                        "chunk >= 16 * slots and no prompt lookup");
        if (model_path.empty())
            throw std::invalid_argument("--model is required");
        if (ids_str.empty() && !serve && probe_pos < 0 && eval_decode_logits_dir.empty())
            throw std::invalid_argument("--ids is required");

        chunk = std::min(chunk, capacity);
        if (probe_prefill && (probe_pos < 0 || chunk < 2 || capacity < chunk ||
                              probe_pos > capacity - chunk))
            throw std::invalid_argument("--probe-prefill requires --probe-pos and room for one chunk");
        if (mode_str != "grouped")
            throw std::invalid_argument("only --mode grouped is supported (ADR-0001)");
        KvMode kv_mode = parse_kv_mode(kv_mode_str);
        std::vector<int> ids = ids_str.empty() ? std::vector<int>{200000} : parse_ids(ids_str);
        // Keep reference runs and explicit one-shot speculative decoding greedy.
        // In serve mode the coordinator selects the drafter per request.
        const bool greedy_default = bench || bench_lora || !eval_lora_dir.empty() ||
                                    probe_generation || (!serve && (!assistant_path.empty() || prompt_lookup));
        const float temp = requested_temp.value_or(greedy_default ? 0.0f : 1.0f);
        // All CLI validations before MuseEngine construction.
        if (!std::isfinite(temp) || temp < 0.0f)
            throw std::invalid_argument("invalid --temp");
        if (top_k < 0)
            throw std::invalid_argument("invalid --top-k");
        if (!std::isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f)
            throw std::invalid_argument("invalid --top-p");
        if (draft_block_set && !draft_adaptive && draft_block > chunk)
            throw std::invalid_argument("--draft-block must be <= --chunk");
        if (inv_shift < 7 || inv_shift > kInvShiftMax)
            throw std::invalid_argument("inv shift must be in [7, 9]");
        if (inv_compact && (!adaptive_split_k || kv_mode != KvMode::GlobalQ4))
            throw std::invalid_argument("--inv-compact requires --adaptive-split-k and Q4 KV");
        if ((sparse_prefill_set && sparse_prefill <= 0) || sparse_prefill < 0 ||
            (sparse_dense_mask && !sparse_prefill) ||
            (sparse_rows != 4 && (!sparse_prefill || qk_int8)))
            throw std::invalid_argument("invalid sparse prefill configuration");
        if (sparse_prefill > 0 && (!adaptive_split_k || kv_mode != KvMode::GlobalQ4))
            throw std::invalid_argument("--sparse-prefill requires --adaptive-split-k and Q4 KV");
        if (qk_int8 && !adaptive_split_k)
            throw std::invalid_argument("--qk-int8 requires --adaptive-split-k");
        if (fuse_gate_up && !adaptive_split_k)
            throw std::invalid_argument("--fuse-gate-up requires --adaptive-split-k");
        if (sparse_audit_pos && (!adaptive_split_k || kv_mode != KvMode::GlobalQ4 ||
                                 sparse_prefill != 0 || qk_int8 || chunk != 512 ||
                                 *sparse_audit_pos < kSparseMinPos ||
                                 (*sparse_audit_pos % 512) != 0 ||
                                 *sparse_audit_pos > std::min(capacity, 262144) - 512))
            throw std::invalid_argument("--audit-sparse-pos needs dense adaptive Q4, chunk 512 "
                                        "and a full aligned chunk in [16384, 262144)");
        if (!std::isfinite(adapter_strength))
            throw std::invalid_argument("invalid --adapter-strength");
        if (probe_generation && (serve || probe_prefill || verify_cache_tokens || temp != 0 ||
                                 max_tokens < 2 || probe_pos < DFlashDrafter::kWindow ||
                                 probe_pos > capacity - max_tokens || ids.size() < DFlashDrafter::kWindow ||
                                 ids.size() > size_t(probe_pos)))
            throw std::invalid_argument("--probe-generation requires greedy, --probe-pos, at least "
                                        "2048 suffix IDs and room for generation");
        SamplerConfig sampler{temp, top_k, top_p, seed};
        const SpeculationOptions speculation{
            .sampling = draft_sampling,
            .adaptive_block = serve && !draft_block_set ? true : draft_adaptive,
            .record_gpu_events = (!serve && (temp <= 0 || top_k == 1)) ||
                                 prompt_lookup || cost_policy || profile_draft,
            .lookup = prompt_lookup,
            .cost_policy = cost_policy,
            .window_prefill = serve,
            .checkpoint_tokens = (ram_mib || vram_mib) ? checkpoint_tokens : 0,
            .tail_checkpoint = tail_checkpoint,
        };

        if (serve) {
            struct SigUsr1Handler { static void handle(int) { cancelled = 1; } };
            struct sigaction sa{};
            sa.sa_handler = &SigUsr1Handler::handle;
            sa.sa_flags = 0;
            sigemptyset(&sa.sa_mask);
            if (sigaction(SIGUSR1, &sa, nullptr) != 0)
                throw std::runtime_error("failed to install SIGUSR1 handler");
            std::signal(SIGPIPE, SIG_IGN);
            // Block SIGUSR1 before MuseEngine init so ROCm background threads inherit blocked mask.
            sigset_t block_set; sigemptyset(&block_set); sigaddset(&block_set, SIGUSR1);
            if (pthread_sigmask(SIG_BLOCK, &block_set, nullptr) != 0)
                throw std::runtime_error("failed to block SIGUSR1");
        }
        MuseEngine engine(model_path, capacity, chunk, verify_sha, kv_mode, adaptive_split_k,
                          direct_io, size_t(vram_mib) << 20,
                          ExtraVramBudget{64ULL << 20,
                                          !assistant_path.empty() ? 1900ULL << 20 : 0,
                                          sparse_prefill > 0 ? align_up(SparseScratch::estimated_bytes(WorkspacePlan::kGlobalLayers), 256) : 0,
                                          !vision_path.empty() ? (2048ULL << 20) : 0,
                                          !adapter_name.empty() ? (64ULL << 20) : 0}, batch_slots);
        engine.set_attention_inv_shift(inv_shift, inv_compact);
        if (sparse_prefill > 0)
            engine.set_sparse_prefill(sparse_prefill, sparse_rows, sparse_adaptive, sparse_dense_mask);
        if (qk_int8)
            engine.set_qk_int8(true);
        if (fuse_gate_up)
            engine.enable_gate_fusion();
        if (sparse_audit_pos)
            engine.set_sparse_audit(*sparse_audit_pos);
        std::unique_ptr<LoraAdapter> active_lora;
        if (!adapter_name.empty()) {
            active_lora =
                std::make_unique<LoraAdapter>(adapters_dir, adapter_name, engine.stream_handle());
            engine.set_lora(active_lora.get(), adapter_strength);
        }
        engine.set_hip_graph(!no_graph);
        if (warmup) {
            std::vector<int> w_ids{ids[0]};
            (void)engine.forward_chunk(0, w_ids, false, nullptr);
            engine.reset();
        }

        if (verify_cache_tokens) {
            if (verify_cache_tokens < 1 || verify_cache_tokens > capacity - 9)
                throw std::invalid_argument("invalid cache verification length");
            auto vc = verify_cache(engine, make_repeated_prompt(ids, verify_cache_tokens), lz4,
                                   synthetic_cache);
            std::cout << std::fixed << std::setprecision(3)
                      << "{\"cache_exact\":true,\"tokens\":" << verify_cache_tokens
                      << ",\"synthetic_prefix\":" << (synthetic_cache ? "true" : "false")
                      << ",\"kv_bytes\":" << vc.kv_bytes
                      << ",\"save_ms\":" << vc.save_ms
                      << ",\"restore_ms\":" << vc.restore_ms
                      << ",\"vram_hits\":" << vc.vram_hits
                      << ",\"ram_hits\":" << vc.ram_hits
                      << ",\"vram_demotions\":" << vc.demotions << "}" << std::endl;
            return 0;
        }
        if (probe_generation) {
            std::unique_ptr<DFlashDrafter> drafter;
            if (!assistant_path.empty()) {
                drafter = std::make_unique<DFlashDrafter>(
                    assistant_path, engine.embed_codes(), engine.embed_meta(), engine.lm_head_codes(),
                    engine.lm_head_meta(), engine.stream_handle(), verify_sha);
                drafter->set_graph_enabled(!no_graph);
            }
            int suffix = int(ids.size());
            ids.insert(ids.begin(), probe_pos - suffix, 0);
            engine.seed_generation_probe(ids, suffix, max_tokens, drafter.get());
            RunStats run{};
            DFlashStats spec{};
            std::vector<int> output;
            if (drafter || prompt_lookup)
                output = engine.generate_speculative(drafter.get(), ids, max_tokens, draft_block,
                                                     sampler, speculation, &spec, &run);
            else
                output = engine.generate_tokens(ids, max_tokens, sampler, &run);
            std::string extra = ",\"synthetic_prefix_tokens\":" + std::to_string(probe_pos - suffix);
            if (drafter || prompt_lookup) {
                std::ostringstream details;
                details << speculation_json(spec) << ",\"cycles\":" << spec.cycles
                        << ",\"accepted_drafts\":" << spec.total_accepted_drafts
                        << ",\"proposed_drafts\":" << spec.total_proposed
                        << ",\"accept_rate\":" << spec.accept_rate
                        << ",\"bypass_steps\":" << spec.bypass_steps
                        << ",\"draft_fwd_ms\":" << spec.draft_fwd_ms
                        << ",\"draft_head_ms\":" << spec.draft_head_ms
                        << ",\"draft_selector_ms\":" << spec.draft_selector_ms
                        << ",\"rollback_ms\":" << spec.rollback_ms
                        << ",\"commit_ms\":" << spec.draft_commit_ms;
                extra += details.str();
            }
            print_bench_json(std::cout, mode_str, capacity, chunk, run, output, extra);
            return 0;
        }
        if (probe_prefill) {
            auto tokens = make_repeated_prompt(ids, chunk);
            engine.seed_probe_kv();
            auto stream = engine.stream_handle();
            engine.forward_chunk(probe_pos, tokens);
            HIP(hipStreamSynchronize(stream));
            // Rewriting the same chunk is safe: the SWA ring includes chunk
            // spare slots, so the prefix read on each repeat is unchanged.
            for (int trial = 0; trial < 2; ++trial) {
                auto start = std::chrono::steady_clock::now();
                engine.forward_chunk(probe_pos, tokens);
                HIP(hipStreamSynchronize(stream));
                double ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - start).count();
                std::cout << "{\"synthetic_prefix\":true,\"pos\":" << probe_pos
                          << ",\"chunk\":" << chunk << ",\"trial\":" << trial
                          << ",\"forward_ms\":" << ms << ",\"tok_s\":" << chunk * 1000.0 / ms << "}\n";
            }
            return 0;
        }
        if (probe_pos >= 0) {
            int steps = std::clamp(max_tokens, 4, 128);
            auto prof = engine.bench_decode_at(probe_pos, ids[0], steps);
            std::cout << std::fixed << std::setprecision(2)
                      << "{\"mode\":\"" << prof.mode << "\",\"kv_mode\":\"" << kv_mode_str
                      << "\",\"capacity\":" << capacity << ",\"chunk\":" << chunk
                      << ",\"adaptive_split_k\":" << (adaptive_split_k ? "true" : "false")
                      << ",\"pos\":" << prof.pos << ",\"steps\":" << prof.steps
                      << ",\"op_local_splits\":" << prof.op_splits.local
                      << ",\"op_global_splits\":" << prof.op_splits.global
                      << ",\"first_timed_pos\":" << prof.pos + 1
                      << ",\"last_timed_pos\":" << prof.pos + prof.steps
                      << ",\"local_attn_us\":" << prof.local_l0.attn_us
                      << ",\"local_splitk_us\":" << prof.local_l0.splitk_us
                      << ",\"global_attn_us\":" << prof.global_l3.attn_us
                      << ",\"global_splitk_us\":" << prof.global_l3.splitk_us
                      << ",\"local_gate_up_us\":" << prof.local_l0.gate_up_us
                      << ",\"local_swiglu_us\":" << prof.local_l0.swiglu_us
                      << ",\"local_down_us\":" << prof.local_l0.down_us
                      << ",\"global_gate_up_us\":" << prof.global_l3.gate_up_us
                      << ",\"global_swiglu_us\":" << prof.global_l3.swiglu_us
                      << ",\"global_down_us\":" << prof.global_l3.down_us
                      << ",\"gpu_p50_ms\":" << prof.gpu_p50_ms
                      << ",\"gpu_p95_ms\":" << prof.gpu_p95_ms
                      << ",\"wall_mean_ms\":" << prof.wall_mean_ms
                      << ",\"decode_tok_s\":" << prof.decode_tok_s
                      << ",\"peak_vram_mib\":" << (engine.peak_vram_bytes() >> 20)
                      << ",\"total_vram_mib\":" << (engine.total_vram_bytes() >> 20) << "}\n";
            return 0;
        }

        if (profile_decode) {
            engine.reset();
            for (size_t off = 0; off < ids.size(); off += size_t(chunk)) {
                auto sub = std::span<const int>(ids).subspan(
                    off, std::min(size_t(chunk), ids.size() - off));
                engine.forward_chunk(int(off), sub, false, nullptr);
            }
            int next_tok = engine.sample_token(sampler);
            auto prof = engine.profile_decode(int(ids.size()), next_tok,
                                              std::max(8, std::min(max_tokens, 64)), !no_graph);
            auto print_layer = [](const LayerOpProfile &lp) {
                std::cout << "{\"in_norm_us\":" << lp.in_norm_us
                          << ",\"qkvg_us\":" << lp.qkvg_us
                          << ",\"qkv_rope_us\":" << lp.qkv_rope_us
                          << ",\"attn_us\":" << lp.attn_us
                          << ",\"splitk_us\":" << lp.splitk_us
                          << ",\"a8_us\":" << lp.a8_us
                          << ",\"o_us\":" << lp.o_us
                          << ",\"post_attn_us\":" << lp.post_attn_us
                          << ",\"pre_ffn_us\":" << lp.pre_ffn_us
                          << ",\"gate_up_us\":" << lp.gate_up_us
                          << ",\"swiglu_us\":" << lp.swiglu_us
                          << ",\"down_us\":" << lp.down_us
                          << ",\"post_ffn_us\":" << lp.post_ffn_us
                          << ",\"sum_us\":" << lp.sum_us << "}";
            };
            std::cout << std::fixed << std::setprecision(2)
                      << "{\"mode\":\"" << prof.mode << "\",\"pos\":" << prof.pos
                      << ",\"steps\":" << prof.steps
                      << ",\"op_local_splits\":" << prof.op_splits.local
                      << ",\"op_global_splits\":" << prof.op_splits.global
                      << ",\"first_timed_pos\":" << prof.pos + 1
                      << ",\"last_timed_pos\":" << prof.pos + prof.steps
                      << ",\"launches_per_step\":" << prof.launches_per_step
                      << ",\"fused\":" << (prof.fused ? "true" : "false")
                      << ",\"hip_graph\":" << (prof.hip_graph ? "true" : "false")
                      << ",\"embed_us\":" << prof.embed_us << ",\"local_l0\":";
            print_layer(prof.local_l0);
            std::cout << ",\"global_l3\":";
            print_layer(prof.global_l3);
            std::cout << ",\"final_norm_us\":" << prof.final_norm_us
                      << ",\"lm_head_us\":" << prof.lm_head_us
                      << ",\"softcap_us\":" << prof.softcap_us
                      << ",\"sample_us\":" << prof.sample_us
                      << ",\"projected_52_op_ms\":" << prof.projected_52_op_ms
                      << ",\"gpu_mean_ms\":" << prof.gpu_mean_ms
                      << ",\"gpu_p50_ms\":" << prof.gpu_p50_ms
                      << ",\"gpu_p95_ms\":" << prof.gpu_p95_ms
                      << ",\"wall_mean_ms\":" << prof.wall_mean_ms
                      << ",\"wall_p50_ms\":" << prof.wall_p50_ms
                      << ",\"wall_p95_ms\":" << prof.wall_p95_ms
                      << ",\"host_gap_ms\":" << prof.host_gap_ms
                      << ",\"decode_tok_s\":" << prof.decode_tok_s << "}\n";
            return 0;
        }

        if (!dump_dir.empty()) {
            std::filesystem::path out_dir(dump_dir);
            std::filesystem::create_directories(out_dir);
            TraceData trace;
            engine.forward_chunk(0, ids, true, &trace);
            std::ofstream meta(out_dir / "meta.json", std::ios::trunc);
            meta << "{\"m\":" << trace.m << ",\"mode\":\"" << mode_str << "\",\"revision\":\""
                 << engine.revision() << "\",\"keys\":[";
            bool first = true;
            for (const auto &[k, vec] : trace.tensors) {
                write_bin(out_dir / (k + ".bin"), vec);
                if (!first)
                    meta << ",";
                first = false;
                meta << "\"" << k << "\"";
            }
            meta << "]}\n";
            write_bin(out_dir / "final_norm.bin", trace.final_norm);
            write_bin(out_dir / "logits.bin", trace.logits);
            std::cout << "{\"dump_dir\":\"" << dump_dir << "\",\"m\":" << trace.m
                      << ",\"cold_start_ms\":" << std::fixed << std::setprecision(2)
                      << engine.cold_start_ms() << "}\n";
            return 0;
        }

        if (verify_chunking) {
            auto ref_logits = engine.forward_prompt_chunked(ids, 1);
            auto l4 = engine.forward_prompt_chunked(ids, std::min(4, chunk));
            auto lmax = engine.forward_prompt_chunked(ids, std::min<int>(int(ids.size()), chunk));
            auto e4 = error(l4, ref_logits);
            auto emax = error(lmax, ref_logits);
            int ref_top1 = int(std::max_element(ref_logits.begin(), ref_logits.end()) -
                               ref_logits.begin());
            int top1_4 = int(std::max_element(l4.begin(), l4.end()) - l4.begin());
            int top1_max = int(std::max_element(lmax.begin(), lmax.end()) - lmax.begin());

            // Also verify sampling determinism: same seed -> identical output; top_k=1 & temp=0 match greedy.
            engine.reset();
            auto g_greedy = engine.generate_tokens(ids, std::min(max_tokens, 8),
                                                   SamplerConfig{0.0f, 0, 1.0f, seed});
            engine.reset();
            auto g_k1 = engine.generate_tokens(ids, std::min(max_tokens, 8),
                                               SamplerConfig{0.8f, 1, 0.95f, seed});
            engine.reset();
            auto g_s1 = engine.generate_tokens(ids, std::min(max_tokens, 8),
                                               SamplerConfig{0.7f, 40, 0.95f, seed});
            engine.reset();
            auto g_s2 = engine.generate_tokens(ids, std::min(max_tokens, 8),
                                               SamplerConfig{0.7f, 40, 0.95f, seed});
            if (g_greedy != g_k1)
                throw std::runtime_error("top_k=1 diverged from greedy");
            if (g_s1 != g_s2)
                throw std::runtime_error("sampling with identical seed is not deterministic");

            // One RNG draw per token, including CPU fallback and checkpoint restore.
            engine.reset_sampler();
            uint64_t expected = seed ? seed : 0x9e3779b97f4a7c15ULL;
            for (int k : {0, 32, 0, 32}) {
                engine.sample_token(SamplerConfig{0.7f, k, 0.95f, seed});
                expected ^= expected >> 12;
                expected ^= expected << 25;
                expected ^= expected >> 27;
                auto state = engine.snapshot();
                if (!state.initialized || state.rng != expected)
                    throw std::runtime_error("RNG diverged across sampler switch");
                engine.reset_sampler();
                engine.restore_snapshot(state);
            }

            std::cout << std::setprecision(6)
                      << "{\"verify_chunking\":true,\"m\":" << ids.size()
                      << ",\"mode\":\"" << mode_str << "\",\"chunk1_top1\":" << ref_top1
                      << ",\"chunk4_top1\":" << top1_4 << ",\"chunk_full_top1\":" << top1_max
                      << ",\"chunk4_rel_l2\":" << std::scientific << e4.rel_l2
                      << ",\"chunk4_max_abs\":" << e4.max_abs
                      << ",\"chunk_full_rel_l2\":" << emax.rel_l2
                      << ",\"chunk_full_max_abs\":" << emax.max_abs
                      << ",\"sampling_deterministic\":true,\"top_k1_matches_greedy\":true}\n";
            return 0;
        }

        if (test_prefix_reuse) {
            if (ids.size() < 4)
                throw std::invalid_argument("--test-prefix-reuse requires >= 4 prompt tokens");
            size_t split = ids.size() / 2;
            std::vector<int> prefix_part(ids.begin(), ids.begin() + split);
            SamplerConfig g_cfg{}; // deterministic greedy

            // 1. Append
            RunStats st_cold{}, st_append{}, st_full{};
            engine.reset();
            (void)engine.generate_tokens(prefix_part, 1, g_cfg, &st_cold);
            auto out_append = engine.generate_tokens(ids, max_tokens, g_cfg, &st_append);
            engine.reset();
            auto out_full = engine.generate_tokens(ids, max_tokens, g_cfg, &st_full);
            if (out_append != out_full ||
                st_append.prefill_tokens_run != int(ids.size() - split))
                throw std::runtime_error("prefix append failed");

            // 2. Exact repeat (logits valid right after prefill)
            RunStats st_repeat_seed{}, st_repeat{};
            engine.reset();
            (void)engine.generate_tokens(ids, 1, g_cfg, &st_repeat_seed);
            auto out_repeat = engine.generate_tokens(ids, max_tokens, g_cfg, &st_repeat);
            if (out_repeat != out_full || st_repeat.prefill_tokens_run != 0)
                throw std::runtime_error("prefix exact repeat failed");

            // 3. Shorten (from full ids back to prefix_part)
            RunStats st_short{}, st_short_cold{};
            auto out_short = engine.generate_tokens(prefix_part, 8, g_cfg, &st_short);
            engine.reset();
            auto out_short_cold = engine.generate_tokens(prefix_part, 8, g_cfg, &st_short_cold);
            if (out_short != out_short_cold ||
                st_short.prefill_tokens_run != int(prefix_part.size()))
                throw std::runtime_error("prefix shorten failed");

            // 4. Branch (same length with last token mutated)
            std::vector<int> branched = prefix_part;
            branched.back() = (branched.back() == 101) ? 102 : 101;
            RunStats st_branch{}, st_branch_cold{};
            engine.reset();
            (void)engine.generate_tokens(prefix_part, 1, g_cfg, &st_cold);
            auto out_branch = engine.generate_tokens(branched, 8, g_cfg, &st_branch);
            engine.reset();
            auto out_branch_cold = engine.generate_tokens(branched, 8, g_cfg, &st_branch_cold);
            if (out_branch != out_branch_cold ||
                st_branch.prefill_tokens_run != int(branched.size()))
                throw std::runtime_error("prefix branch failed");

            // 5. Two full SWA ring wraps (> 2 * 2048 tokens)
            constexpr size_t kRingPrefixLen = 4120;
            constexpr size_t kRingAppendLen = 16;
            if (capacity < int(kRingPrefixLen + kRingAppendLen + 16))
                throw std::invalid_argument("--capacity >= 4160 required for two-ring-wrap test");
            auto ring_full = make_repeated_prompt(ids, kRingPrefixLen + kRingAppendLen);
            std::vector<int> ring_prefix(ring_full.begin(), ring_full.begin() + kRingPrefixLen);
            RunStats st_ring_seed{}, st_ring_warm{}, st_ring_cold{};
            engine.reset();
            (void)engine.generate_tokens(ring_prefix, 1, g_cfg, &st_ring_seed);
            auto out_ring_warm = engine.generate_tokens(ring_full, 16, g_cfg, &st_ring_warm);
            engine.reset();
            auto out_ring_cold = engine.generate_tokens(ring_full, 16, g_cfg, &st_ring_cold);
            if (out_ring_warm != out_ring_cold ||
                st_ring_warm.prefill_tokens_run != int(kRingAppendLen))
                throw std::runtime_error("prefix two-ring-wrap failed");

            std::cout << std::fixed << std::setprecision(2)
                      << "{\"prefix_reuse_exact\":true"
                      << ",\"append\":{\"prompt_tokens\":" << ids.size()
                      << ",\"prefill_tokens_run\":" << st_append.prefill_tokens_run
                      << ",\"cold_ttft_ms\":" << st_full.ttft_ms
                      << ",\"warm_ttft_ms\":" << st_append.ttft_ms << "}"
                      << ",\"exact_repeat\":{\"prompt_tokens\":" << ids.size()
                      << ",\"prefill_tokens_run\":" << st_repeat.prefill_tokens_run
                      << ",\"warm_ttft_ms\":" << st_repeat.ttft_ms << "}"
                      << ",\"shorten\":{\"prompt_tokens\":" << prefix_part.size()
                      << ",\"prefill_tokens_run\":" << st_short.prefill_tokens_run
                      << ",\"ttft_ms\":" << st_short.ttft_ms << "}"
                      << ",\"branch\":{\"prompt_tokens\":" << branched.size()
                      << ",\"prefill_tokens_run\":" << st_branch.prefill_tokens_run
                      << ",\"ttft_ms\":" << st_branch.ttft_ms << "}"
                      << ",\"two_ring_wraps\":{\"prompt_tokens\":" << ring_full.size()
                      << ",\"reused_tokens\":" << kRingPrefixLen
                      << ",\"prefill_tokens_run\":" << st_ring_warm.prefill_tokens_run
                      << ",\"cold_ttft_ms\":" << st_ring_cold.ttft_ms
                      << ",\"warm_ttft_ms\":" << st_ring_warm.ttft_ms
                      << ",\"generated_tokens\":" << out_ring_warm.size() << "}"
                      << ",\"peak_vram_mib\":" << (st_ring_cold.peak_vram_bytes >> 20)
                      << "}\n";
            return 0;
        }

        if (test_graph) {
            int steps = std::max(16, max_tokens);
            // A. Greedy parity
            RunStats g_off{}, g_on{};
            engine.set_hip_graph(false);
            engine.reset();
            auto out_g_off = engine.generate_tokens(ids, steps, SamplerConfig{}, &g_off);
            engine.set_hip_graph(true);
            engine.reset();
            auto out_g_on = engine.generate_tokens(ids, steps, SamplerConfig{}, &g_on);
            if (out_g_off != out_g_on)
                throw std::runtime_error("HIP Graph greedy parity mismatch");

            // B. Top-K + RNG state parity
            SamplerConfig tok_cfg{0.7f, 40, 0.95f, seed};
            RunStats s_off{}, s_on{};
            engine.set_hip_graph(false);
            engine.reset();
            auto out_s_off = engine.generate_tokens(ids, steps, tok_cfg, &s_off);
            engine.set_hip_graph(true);
            engine.reset();
            auto out_s_on = engine.generate_tokens(ids, steps, tok_cfg, &s_on);
            if (out_s_off != out_s_on)
                throw std::runtime_error("HIP Graph top-k sampling parity mismatch");

            // C. Split-K boundary crossing pos=2048 (prompt 2040 -> generate 20 tokens)
            if (capacity < 2100)
                throw std::invalid_argument("--capacity >= 2100 required for --test-graph");
            auto boundary_ids = make_repeated_prompt(ids, 2040);
            RunStats b_off{}, b_on{};
            engine.set_hip_graph(false);
            engine.reset();
            auto out_b_off = engine.generate_tokens(boundary_ids, 20, SamplerConfig{}, &b_off);
            engine.set_hip_graph(true);
            engine.reset();
            auto out_b_on = engine.generate_tokens(boundary_ids, 20, SamplerConfig{}, &b_on);
            if (out_b_off != out_b_on || b_on.graph_captures < 2)
                throw std::runtime_error("HIP Graph split-K boundary mismatch");

            // D. Prefix append + reset with graph active
            size_t split = std::max<size_t>(1, ids.size() / 2);
            std::vector<int> part(ids.begin(), ids.begin() + split);
            RunStats p_dummy{};
            engine.set_hip_graph(true);
            engine.reset();
            (void)engine.generate_tokens(part, 1, SamplerConfig{}, &p_dummy);
            auto out_p = engine.generate_tokens(ids, steps, SamplerConfig{}, &p_dummy);
            if (out_p != out_g_off)
                throw std::runtime_error("HIP Graph prefix append mismatch");

            // Compare a callback stop during graph replay to a hard limit.
            // A fixed prompt and seed keep this check independent of an
            // early EOS in the caller's prompt.
            auto stop_prompt = make_repeated_prompt({200000, 40, 104, 324, 10733, 159276, 1556, 198}, 32);
            SamplerConfig stop_cfg{0.7f, 40, 0.95f, 906};
            engine.reset();
            auto limited = engine.generate_tokens(stop_prompt, 4, stop_cfg);
            if (limited.size() != 4 || limited.back() == eos || limited.back() == eot)
                throw std::runtime_error("callback test prompt ended before the stop");
            auto expected = engine.snapshot();
            auto resume_prompt = stop_prompt;
            resume_prompt.insert(resume_prompt.end(), limited.begin(), limited.end());
            auto continued = engine.generate_tokens(resume_prompt, 4, stop_cfg);

            engine.reset();
            RunStats stop_stats{}, resume_stats{};
            std::vector<int> emitted;
            auto stopped = engine.generate_tokens(stop_prompt, 8, stop_cfg, &stop_stats, {}, [&](int id) {
                emitted.push_back(id);
                return emitted.size() < 4;
            });
            auto actual = engine.snapshot();
            if (stopped != limited || emitted != limited || stop_stats.graph_replays != 3 ||
                expected.rng != actual.rng || expected.prefix.ids() != actual.prefix.ids())
                throw std::runtime_error("callback stop changed decode state");
            auto resumed = engine.generate_tokens(resume_prompt, 4, stop_cfg, &resume_stats);
            if (resumed != continued || resume_stats.prefill_tokens_run != 1)
                throw std::runtime_error("callback stop changed prefix continuation");

            std::cout << std::fixed << std::setprecision(2)
                      << "{\"hip_graph_parity\":true,\"mode\":\"" << mode_str << "\""
                      << ",\"greedy_steps\":" << steps
                      << ",\"graph_off_tok_s\":" << g_off.decode_tok_s
                      << ",\"graph_on_tok_s\":" << g_on.decode_tok_s
                      << ",\"graph_off_p50_ms\":" << g_off.decode_p50_ms
                      << ",\"graph_on_p50_ms\":" << g_on.decode_p50_ms
                      << ",\"graph_on_p95_ms\":" << g_on.decode_p95_ms
                      << ",\"greedy_captures\":" << g_on.graph_captures
                      << ",\"greedy_replays\":" << g_on.graph_replays
                      << ",\"topk_exact\":true,\"topk_captures\":" << s_on.graph_captures
                      << ",\"topk_replays\":" << s_on.graph_replays
                      << ",\"splitk_boundary_exact\":true,\"splitk_captures\":"
                      << b_on.graph_captures << ",\"splitk_replays\":" << b_on.graph_replays
                      << ",\"callback_stop_exact\":true,\"prefix_reset_exact\":true}\n";
            return 0;
        }

        if (test_lora) {
            int steps = std::max(16, max_tokens);
            // 1. Load all 3 pinned adapters cleanly (invalid/unknown rejected without poison)
            bool bad_rejected = false;
            try {
                LoraAdapter bad(adapters_dir, "invalid_adapter_name", engine.stream_handle());
            } catch (const std::exception &) {
                bad_rejected = true;
            }
            if (!bad_rejected)
                throw std::runtime_error("failed to reject invalid LoRA adapter");

            LoraAdapter ad_atomic(adapters_dir, "AtomicChat", engine.stream_handle());
            LoraAdapter ad_mr(adapters_dir, "mrfakename", engine.stream_handle());
            LoraAdapter ad_meep(adapters_dir, "meepen", engine.stream_handle());

            // 2. Baseline (disabled)
            engine.set_lora(nullptr, 0.0f);
            engine.reset();
            auto base_out = engine.generate_tokens(ids, steps, SamplerConfig{});

            // 3. Strength == 0 must match baseline bit-for-bit
            engine.set_lora(&ad_atomic, 0.0f);
            auto z_out = engine.generate_tokens(ids, steps, SamplerConfig{});
            if (z_out != base_out)
                throw std::runtime_error("strength=0 LoRA output differed from baseline");

            // 4. Cold-start baselines for each adapter at active strength
            auto run_cold = [&](const LoraAdapter &ad, float s) {
                engine.reset();
                engine.set_lora(&ad, s);
                return engine.generate_tokens(ids, steps, SamplerConfig{});
            };
            auto cold_atomic = run_cold(ad_atomic, adapter_strength);
            auto cold_mr = run_cold(ad_mr, adapter_strength);
            auto cold_meep = run_cold(ad_meep, adapter_strength);

            // 5. Same-session live switching without manual engine.reset():
            // PrefixKey must invalidate KV cleanly across adapter & scale switches!
            engine.reset();
            engine.set_lora(nullptr);
            RunStats st_base{};
            auto s_base = engine.generate_tokens(ids, steps, SamplerConfig{}, &st_base);
            if (s_base != base_out)
                throw std::runtime_error("live session baseline mismatch");

            engine.set_lora(&ad_atomic, adapter_strength);
            RunStats st_at{};
            auto s_at = engine.generate_tokens(ids, steps, SamplerConfig{}, &st_at);
            if (s_at != cold_atomic || st_at.prefill_tokens_run != int(ids.size()))
                throw std::runtime_error("AtomicChat live switch prefix/output mismatch");

            // Repeat same adapter+strength extending full prior history -> must reuse prefix!
            std::vector<int> ext = ids;
            ext.insert(ext.end(), s_at.begin(), s_at.end());
            RunStats st_reuse{};
            (void)engine.generate_tokens(ext, 4, SamplerConfig{}, &st_reuse);
            if (st_reuse.prefill_tokens_run != 1)
                throw std::runtime_error("expected prefix reuse under same LoRA config");

            // Change strength -> must invalidate prefix!
            engine.set_lora(&ad_atomic, adapter_strength * 0.5f);
            RunStats st_half{};
            (void)engine.generate_tokens(ids, 4, SamplerConfig{}, &st_half);
            if (st_half.prefill_tokens_run != int(ids.size()))
                throw std::runtime_error("expected prefix invalidation on strength change");

            engine.set_lora(&ad_mr, adapter_strength);
            RunStats st_mr{};
            auto s_mr = engine.generate_tokens(ids, steps, SamplerConfig{}, &st_mr);
            if (s_mr != cold_mr || st_mr.prefill_tokens_run != int(ids.size()))
                throw std::runtime_error("mrfakename live switch prefix/output mismatch");

            engine.set_lora(&ad_meep, adapter_strength);
            RunStats st_meep{};
            auto s_meep = engine.generate_tokens(ids, steps, SamplerConfig{}, &st_meep);
            if (s_meep != cold_meep || st_meep.prefill_tokens_run != int(ids.size()))
                throw std::runtime_error("meepen live switch prefix/output mismatch");

            // Return to off -> must match baseline bit-for-bit!
            engine.set_lora(nullptr);
            RunStats st_off{};
            auto s_off = engine.generate_tokens(ids, steps, SamplerConfig{}, &st_off);
            if (s_off != base_out || st_off.prefill_tokens_run != int(ids.size()))
                throw std::runtime_error("return to LoRA-off failed to restore baseline");

            // Also verify DFlash-2 ignores LoRA cleanly when disabled
            bool dflash_unaffected = true;
            if (!assistant_path.empty()) {
                DFlashDrafter drafter(assistant_path, engine.embed_codes(), engine.embed_meta(),
                                      engine.lm_head_codes(), engine.lm_head_meta(),
                                      engine.stream_handle(), false);
                drafter.set_graph_enabled(!no_graph);
                auto df_out =
                    engine.generate_tokens_dflash(drafter, ids, steps, 16, SamplerConfig{});
                dflash_unaffected = (df_out == base_out);
                if (!dflash_unaffected)
                    throw std::runtime_error("DFlash parity affected after LoRA switch");

                // This prompt diverges at token four if verify uses the prefill LoRA reduction.
                const std::vector<int> probe{200000, 123, 419, 888};
                engine.set_lora(&ad_meep, 1.0f);
                const auto expected = engine.generate_tokens(probe, 24, SamplerConfig{});
                for (int block : {16, 8, 4}) {
                    const auto actual = engine.generate_tokens_dflash(
                        drafter, probe, 24, block, SamplerConfig{});
                    if (actual != expected)
                        throw std::runtime_error("DFlash verification diverged with meepen");
                }
                engine.set_lora(nullptr);
            }

            std::cout << std::fixed << std::setprecision(2)
                      << "{\"lora_parity_ok\":true,\"mode\":\"" << mode_str
                      << "\",\"strength\":" << adapter_strength
                      << ",\"bad_rejected\":true,\"zero_strength_exact\":true"
                      << ",\"live_switch_exact\":true,\"prefix_reuse_same_config\":true"
                      << ",\"prefix_invalidated_on_switch\":true,\"off_restores_baseline\":true"
                      << ",\"dflash_unaffected\":" << (dflash_unaffected ? "true" : "false")
                      << ",\"adapters\":{"
                      << "\"AtomicChat\":{\"rank\":" << ad_atomic.rank()
                      << ",\"load_ms\":" << ad_atomic.load_ms()
                      << ",\"vram_mib\":" << (double(ad_atomic.vram_bytes()) / (1024.0 * 1024.0))
                      << "},\"mrfakename\":{\"rank\":" << ad_mr.rank()
                      << ",\"load_ms\":" << ad_mr.load_ms()
                      << ",\"vram_mib\":" << (double(ad_mr.vram_bytes()) / (1024.0 * 1024.0))
                      << "},\"meepen\":{\"rank\":" << ad_meep.rank()
                      << ",\"load_ms\":" << ad_meep.load_ms()
                      << ",\"vram_mib\":" << (double(ad_meep.vram_bytes()) / (1024.0 * 1024.0))
                      << "}}}\n";
            return 0;
        }

        if (bench_lora) {
            std::cout << std::fixed << std::setprecision(2) << "{\"mode\":\"" << mode_str
                      << "\",\"strength\":" << adapter_strength << ",\"runs\":[";

            engine.reset();
            engine.set_lora(nullptr);
            RunStats sb{};
            auto ob = engine.generate_tokens(ids, max_tokens, sampler, &sb);
            print_lora_bench_run_json(std::cout, "off", 0, 0.0, 0, 0.0, sb, ob);

            for (const char *aname : {"AtomicChat", "mrfakename", "meepen"}) {
                LoraAdapter ad(adapters_dir, aname, engine.stream_handle());
                auto sw0 = std::chrono::steady_clock::now();
                engine.set_lora(&ad, adapter_strength);
                auto sw1 = std::chrono::steady_clock::now();
                double sw_ms = std::chrono::duration<double, std::milli>(sw1 - sw0).count();
                RunStats st{};
                auto oo = engine.generate_tokens(ids, max_tokens, sampler, &st);
                std::cout << ",";
                print_lora_bench_run_json(std::cout, aname, ad.rank(), ad.load_ms(),
                                          ad.vram_bytes(), sw_ms, st, oo);
                engine.set_lora(nullptr);
            }
            std::cout << "]}\n";
            return 0;
        }

        if (!eval_lora_dir.empty()) {
            auto named_prompts = parse_named_prompts(eval_prompts_str);
            for (const auto &[pname, pids] : named_prompts) {
                if (int(pids.size()) > chunk)
                    throw std::invalid_argument("eval prompt '" + pname +
                                                "' exceeds --chunk capacity");
            }
            std::filesystem::path out_dir(eval_lora_dir);
            std::filesystem::create_directories(out_dir);

            std::vector<std::pair<std::string, std::unique_ptr<LoraAdapter>>> loaded;
            loaded.reserve(3);
            for (const char *aname : {"AtomicChat", "mrfakename", "meepen"}) {
                loaded.emplace_back(
                    aname, std::make_unique<LoraAdapter>(adapters_dir, aname, engine.stream_handle()));
            }

            struct EvalEntry {
                std::string name;
                const LoraAdapter *ptr;
            };
            std::vector<EvalEntry> configs;
            configs.push_back({"off", nullptr});
            for (const auto &[aname, ad_ptr] : loaded)
                configs.push_back({aname, ad_ptr.get()});

            // greedy_samples[pname][aname] = 24 tokens (grouped mode only)
            std::map<std::string, std::map<std::string, std::vector<int>>> greedy_samples;
            struct BenchItem {
                std::string name;
                int rank;
                double load_ms;
                size_t ad_bytes;
                double sw_ms;
                RunStats st;
                std::vector<int> out_ids;
            };
            std::vector<BenchItem> bench_items;
            bench_items.reserve(configs.size());

            for (const auto &cfg : configs) {
                auto sw0 = std::chrono::steady_clock::now();
                engine.set_lora(cfg.ptr, cfg.ptr ? adapter_strength : 0.0f);
                auto sw1 = std::chrono::steady_clock::now();
                double sw_ms = std::chrono::duration<double, std::milli>(sw1 - sw0).count();

                for (const auto &[pname, pids] : named_prompts) {
                    engine.reset();
                    TraceData trace;
                    engine.forward_chunk(0, pids, true, &trace);
                    write_bin(out_dir / (mode_str + "_" + cfg.name + "_" + pname + "_logits.bin"),
                              trace.logits);
                    engine.reset();
                    greedy_samples[pname][cfg.name] =
                        engine.generate_tokens(pids, 24, SamplerConfig{});
                }

                engine.reset();
                RunStats st{};
                auto ob = engine.generate_tokens(ids, max_tokens, sampler, &st);
                bench_items.push_back({cfg.name, cfg.ptr ? cfg.ptr->rank() : 0,
                                       cfg.ptr ? cfg.ptr->load_ms() : 0.0,
                                       cfg.ptr ? cfg.ptr->vram_bytes() : size_t(0), sw_ms, st,
                                       std::move(ob)});
            }
            engine.set_lora(nullptr);

            std::cout << std::fixed << std::setprecision(2) << "{\"mode\":\"" << mode_str
                      << "\",\"strength\":" << adapter_strength << ",\"bench\":{\"mode\":\""
                      << mode_str << "\",\"strength\":" << adapter_strength << ",\"runs\":[";
            for (size_t i = 0; i < bench_items.size(); ++i) {
                if (i)
                    std::cout << ",";
                const auto &b = bench_items[i];
                print_lora_bench_run_json(std::cout, b.name.c_str(), b.rank, b.load_ms, b.ad_bytes,
                                          b.sw_ms, b.st, b.out_ids);
            }
            std::cout << "]},\"greedy_samples_24tok\":{";
            bool first_p = true;
            for (const auto &[pname, pids] : named_prompts) {
                (void)pids;
                if (!first_p)
                    std::cout << ",";
                first_p = false;
                std::cout << "\"" << json_escape(pname) << "\":{";
                bool first_a = true;
                for (const auto &cfg : configs) {
                    if (!first_a)
                        std::cout << ",";
                    first_a = false;
                    const auto &toks = greedy_samples.at(pname).at(cfg.name);
                    std::cout << "\"" << json_escape(cfg.name) << "\":[";
                    for (size_t j = 0; j < toks.size(); ++j)
                        std::cout << (j ? "," : "") << toks[j];
                    std::cout << "]";
                }
                std::cout << "}";
            }
            std::cout << "}}\n";
            return 0;
        }

        if (!eval_decode_logits_dir.empty()) {
            if (eval_prompts_file.empty())
                throw std::invalid_argument("--eval-decode-logits requires --eval-prompts-file");
            auto named_prompts = parse_prompts_file(eval_prompts_file);
            std::filesystem::path out_dir(eval_decode_logits_dir);
            std::filesystem::create_directories(out_dir);
            std::cout << "{\"mode\":\"" << mode_str << "\",\"kv_mode\":\"" << kv_mode_str
                      << "\",\"adaptive_split_k\":" << (adaptive_split_k ? "true" : "false")
                      << ",\"chunk\":" << chunk << ",\"capacity\":" << capacity
                      << ",\"eval_verify_block\":" << eval_verify_block
                      << ",\"prompts\":[";
            for (size_t i = 0; i < named_prompts.size(); ++i) {
                const auto &[pname, prefix_len, pids] = named_prompts[i];
                std::string logits_file = pname + "_logits.bin";
                auto top1_ids = engine.dump_decode_logits(pids, prefix_len,
                                                          (out_dir / logits_file).string(), eval_verify_block);
                engine.reset();
                std::vector<int> prefix_ids(pids.begin(), pids.begin() + prefix_len);
                auto greedy_ids =
                    engine.generate_tokens(prefix_ids, max_tokens, SamplerConfig{});
                if (i)
                    std::cout << ",";
                std::cout << "{\"name\":\"" << json_escape(pname) << "\",\"prefix_len\":" << prefix_len
                          << ",\"decode_steps\":" << top1_ids.size()
                          << ",\"logits_file\":\"" << json_escape(logits_file) << "\",\"top1_ids\":[";
                for (size_t j = 0; j < top1_ids.size(); ++j)
                    std::cout << (j ? "," : "") << top1_ids[j];
                std::cout << "],\"greedy_ids\":[";
                for (size_t j = 0; j < greedy_ids.size(); ++j)
                    std::cout << (j ? "," : "") << greedy_ids[j];
                std::cout << "]}";
            }
            std::cout << "]}\n";
            return 0;
        }

        if (serve) {
            if (!vision_path.empty()) engine.load_vision(vision_path, vision_a8);
            const bool cache_enabled = (ram_mib > 0 || vram_mib > 0);
            const size_t pinned_l2_cap =
                std::min(size_t(ram_mib) << 20, size_t(2ULL << 30));
            // Declare transfer before coordinator so SessionCache destroys before KvTransfer.
            auto transfer = engine.transfer(pinned_l2_cap);
            std::unique_ptr<DFlashDrafter> drafter;
            if (!assistant_path.empty()) {
                drafter = std::make_unique<DFlashDrafter>(
                    assistant_path, engine.embed_codes(), engine.embed_meta(),
                    engine.lm_head_codes(), engine.lm_head_meta(), engine.stream_handle(),
                    verify_sha, batch_slots);
                drafter->set_graph_enabled(!no_graph);
                transfer.attach_assistant(drafter->kv_cache_dev(), drafter->kv_cache_bytes());
            }
            struct MuseServeEngineAdapter {
                MuseEngine &eng;
                void prepare_vision(std::span<const int> ids, const std::vector<uint8_t> &rgb) {
                    eng.prepare_vision(ids, rgb);
                }
                void clear_vision() { eng.clear_vision(); }
                DFlashDrafter *draft;
                PrefixKey prefix_key() const { return eng.prefix_key(); }
                int prefix_position() const { return eng.prefix_position(); }
                const PrefixState &active_prefix() const { return eng.active_prefix(); }
                bool has_drafter() const { return draft != nullptr; }
                bool drafter_aligned() const {
                    return draft && draft->ctx_len() == eng.prefix_position();
                }
                void sync_stream() { HIP(hipStreamSynchronize(eng.stream_handle())); }
                void reset_all() {
                    eng.reset();
                    if (draft)
                        draft->reset();
                }
                void reset_drafter() {
                    if (draft)
                        draft->reset();
                }
                void reset_sampler() { eng.reset_sampler(); }
                bool rewind_target_tail(std::span<const int> ids) {
                    return eng.rewind_target_tail(ids);
                }
                SessionCache::State snapshot_for_cache(KvTransfer &t) {
                    return eng.snapshot(draft, &t);
                }
                void restore_from_cache(const SessionCache::State &state, KvTransfer &t) {
                    eng.restore_snapshot(state, draft, &t);
                }
                std::vector<int> generate_speculative_turn(
                    std::span<const int> ids, int limit, int block, const SamplerConfig &sc,
                    const SpeculationOptions &opts, DFlashStats *df_st, RunStats *run_st,
                    std::function<void(bool)> ckpt, std::function<bool(int)> emit) {
                    return eng.generate_speculative(draft, ids, limit, block, sc, opts, df_st,
                                                    run_st, std::move(ckpt), std::move(emit));
                }
                std::vector<int> generate_turn(std::span<const int> ids, int limit,
                                               const SamplerConfig &sc, RunStats *run_st,
                                               std::function<void(bool)> ckpt,
                                               std::function<bool(int)> emit) {
                    return eng.generate_tokens(ids, limit, sc, run_st, std::move(ckpt),
                                               std::move(emit));
                }
                const StartupTiming &startup_timing() const { return eng.startup_timing(); }
            };
            MuseServeEngineAdapter adapter{engine, drafter.get()};
            ServeCoordinatorConfig cfg;
            cfg.mode_str = mode_str;
            cfg.capacity = capacity;
            cfg.chunk = chunk;
            cfg.default_max_tokens = max_tokens;
            cfg.default_sampler = sampler;
            cfg.cache_enabled = cache_enabled;
            cfg.min_tokens = min_tokens;
            cfg.cadence = CheckpointCadence{checkpoint_tokens, tail_checkpoint};
            cfg.serve_draft_adaptive = draft_block_set ? draft_adaptive : true;
            cfg.serve_draft_block = draft_block_set ? draft_block : 16;
            cfg.prompt_lookup = prompt_lookup;
            cfg.cost_policy = cost_policy;
            cfg.agent_checkpoints = agent_checkpoints;
            cfg.trace_layers = trace_layers;
            cfg.profile_draft = profile_draft;
            cfg.startup_breakdown = startup_breakdown;
            cfg.speculation = speculation;
            if (batch_slots > 1) {
                SessionCache cache(size_t(ram_mib) << 20, max_sessions, block_tokens, min_tokens,
                                   lz4, engine.effective_l1_bytes());
                using Coordinator = SessionCoordinator<MuseServeEngineAdapter, KvTransfer>;
                std::vector<std::unique_ptr<Coordinator>> sessions;
                for (int i = 0; i < batch_slots; ++i)
                    sessions.push_back(std::make_unique<Coordinator>(adapter, transfer, std::ref(cache), cfg));
                engine.prepare_batch();
                multi_serve(sessions, [&](int slot) {
                    engine.bind_slot(slot, transfer, drafter.get());
                }, engine.effective_l1_bytes(), engine.slot_bytes() +
                   (drafter ? drafter->kv_cache_bytes() : 0), std::cin, std::cout);
                return 0;
            }
            SessionCoordinator coordinator(
                adapter, transfer,
                SessionCache(size_t(ram_mib) << 20, max_sessions, block_tokens, min_tokens, lz4,
                             size_t(vram_mib) << 20),
                cfg);
        std::string line;
            std::string stdin_buf;
            size_t scan_pos = 0;
            constexpr size_t kMaxStdinLineBytes = 128ULL << 20;
            auto read_stdin_line = [&]() -> bool {
                while (true) {
                    if (stdin_buf.size() > kMaxStdinLineBytes)
                        throw std::runtime_error("stdin line exceeds maximum length");
                    auto nl = stdin_buf.find('\n', scan_pos);
                    if (nl != std::string::npos) {
                        line = stdin_buf.substr(0, nl);
                        stdin_buf.erase(0, nl + 1);
                        scan_pos = 0;
                        if (!line.empty() && line.back() == '\r') line.pop_back();
                        return true;
                    }
                    scan_pos = stdin_buf.size();
                    pollfd pfd{STDIN_FILENO, POLLIN, 0};
                    int rc;
                    do { rc = ::poll(&pfd, 1, -1); } while (rc < 0 && errno == EINTR);
                    if (rc <= 0 || (pfd.revents & (POLLIN | POLLHUP | POLLERR)) == 0) {
                        if (!stdin_buf.empty()) {
                            line = stdin_buf;
                            stdin_buf.clear();
                            scan_pos = 0;
                            if (!line.empty() && line.back() == '\r') line.pop_back();
                            return true;
                        }
                        return false;
                    }
                    char buf[65536];
                    ssize_t r;
                    do { r = ::read(STDIN_FILENO, buf, sizeof(buf)); } while (r < 0 && errno == EINTR);
                    if (r <= 0) {
                        if (!stdin_buf.empty()) {
                            line = stdin_buf;
                            stdin_buf.clear();
                            scan_pos = 0;
                            if (!line.empty() && line.back() == '\r') line.pop_back();
                            return true;
                        }
                        return false;
                    }
                    stdin_buf.append(buf, size_t(r));
                    if (stdin_buf.size() > kMaxStdinLineBytes)
                        throw std::runtime_error("stdin line exceeds maximum length");
                }
            };
            auto ack_reader = [&](std::string &ack) -> bool {
                sigset_t old_mask;
                (void)pthread_sigmask(SIG_SETMASK, nullptr, &old_mask);
                sigset_t block_set; sigemptyset(&block_set); sigaddset(&block_set, SIGUSR1);
                (void)pthread_sigmask(SIG_BLOCK, &block_set, nullptr);
                struct SigUsr1Guard {
                    sigset_t old_mask;
                    ~SigUsr1Guard() noexcept {
                        (void)pthread_sigmask(SIG_SETMASK, &old_mask, nullptr);
                    }
                } guard{old_mask};
                sigset_t unblocked_mask = old_mask;
                sigdelset(&unblocked_mask, SIGUSR1);
                while (!cancelled) {
                    auto nl = stdin_buf.find('\n');
                    if (nl != std::string::npos) {
                        if (nl > kMaxStdinLineBytes)
                            throw std::runtime_error("stdin line exceeds maximum length");
                        ack = stdin_buf.substr(0, nl);
                        stdin_buf.erase(0, nl + 1);
                        scan_pos = 0;
                        if (!ack.empty() && ack.back() == '\r') ack.pop_back();
                        return !cancelled;
                    }
                    pollfd pfd{STDIN_FILENO, POLLIN, 0};
                    int rc = ::ppoll(&pfd, 1, nullptr, &unblocked_mask);
                    if (rc < 0 && errno == EINTR) {
                        if (cancelled) return false;
                        continue;
                    }
                    if (rc <= 0 || !(pfd.revents & POLLIN)) return false;
                    char buf[65536];
                    ssize_t r = ::read(STDIN_FILENO, buf, sizeof(buf));
                    if (r < 0 && errno == EINTR) {
                        if (cancelled) return false;
                        continue;
                    }
                    if (r <= 0) return false;
                    stdin_buf.append(buf, size_t(r));
                    if (stdin_buf.size() > kMaxStdinLineBytes)
                        throw std::runtime_error("stdin line exceeds maximum length");
                }
                return false;
            };
            while (true) {
                if (!read_stdin_line())
                    break;
                cancelled = 0;
                struct SigUsr1UnblockGuard {
                    ~SigUsr1UnblockGuard() noexcept {
                        sigset_t block_set; sigemptyset(&block_set); sigaddset(&block_set, SIGUSR1);
                        (void)pthread_sigmask(SIG_BLOCK, &block_set, nullptr);
                    }
                } sig_guard{};
                sigset_t unblock_set; sigemptyset(&unblock_set); sigaddset(&unblock_set, SIGUSR1);
                (void)pthread_sigmask(SIG_UNBLOCK, &unblock_set, nullptr);
                coordinator.handle_line(line, std::cout, std::cerr,
                                        [&] { return cancelled != 0; }, nullptr, ack_reader);
            }
            return 0;
        }
        InferenceTrace cli_trace(trace_layers, "cli");
        RunStats stats{};
        std::vector<int> out_ids;
        const bool sampled_request = !sampler.greedy();
        const char *fallback = dflash_fallback(sampler, draft_sampling, !assistant_path.empty(),
                                               chunk, draft_block);
        if (!dump_dflash_dir.empty() || test_dflash || bench_dflash || !*fallback) {
            if (assistant_path.empty())
                throw std::invalid_argument("--assistant <path> is required for DFlash modes");
            DFlashDrafter drafter(assistant_path, engine.embed_codes(), engine.embed_meta(),
                                  engine.lm_head_codes(), engine.lm_head_meta(),
                                  engine.stream_handle(), verify_sha);
            drafter.set_graph_enabled(!no_graph);

            if (!dump_dflash_dir.empty()) {
                auto tr = engine.dump_dflash_trace(drafter, ids, draft_block, dump_dflash_dir);
                std::cout << "{\"dflash_trace_dumped\":true,\"dir\":\"" << json_escape(dump_dflash_dir)
                          << "\",\"block_size\":" << tr.block_size << ",\"drafts\":[";
                for (size_t i = 0; i < tr.drafts.size(); ++i)
                    std::cout << (i ? "," : "") << tr.drafts[i];
                std::cout << "]}\n";
                return 0;
            }

            if (test_dflash) {
                // 1. Refuse speculative non-greedy sampling without distribution audit
                bool refused_sampling = false;
                try {
                    SamplerConfig bad_sampler{0.7f, 40, 0.95f, seed};
                    (void)engine.generate_tokens_dflash(drafter, ids, 8, draft_block, bad_sampler);
                } catch (const std::invalid_argument &) {
                    refused_sampling = true;
                }
                if (!refused_sampling)
                    throw std::runtime_error("DFlash failed to refuse non-greedy sampling");

                // 2. Standalone baseline for exact greedy reference
                engine.reset();
                auto ref_b16 = engine.generate_tokens(ids, max_tokens, SamplerConfig{});

                // 3. Normal DFlash block=16, block=8, block=4, and adaptive EMA parity
                DFlashStats st16{}, st8{}, st4{}, st_adapt{}, st_adapt_forced{};
                auto out16 =
                    engine.generate_tokens_dflash(drafter, ids, max_tokens, 16, SamplerConfig{}, &st16);
                if (out16 != ref_b16)
                    throw std::runtime_error("DFlash block=16 greedy parity mismatch");
                auto out8 =
                    engine.generate_tokens_dflash(drafter, ids, max_tokens, 8, SamplerConfig{}, &st8);
                if (out8 != ref_b16)
                    throw std::runtime_error("DFlash block=8 greedy parity mismatch");
                auto out4 =
                    engine.generate_tokens_dflash(drafter, ids, max_tokens, 4, SamplerConfig{}, &st4);
                if (out4 != ref_b16)
                    throw std::runtime_error("DFlash block=4 greedy parity mismatch");
                auto out_adapt = engine.generate_tokens_dflash(drafter, ids, max_tokens, 16,
                                                               SamplerConfig{}, &st_adapt, nullptr,
                                                               true);
                if (out_adapt != ref_b16)
                    throw std::runtime_error("DFlash adaptive EMA greedy parity mismatch");
                {
                    int bad_tok = (ref_b16.size() > 1 && ref_b16[1] == 0) ? 1 : 0;
                    std::vector<std::vector<int>> adapt_fc{
                        std::vector<int>(15, bad_tok),
                        std::vector<int>(15, bad_tok),
                        std::vector<int>(7, bad_tok),
                        std::vector<int>(7, bad_tok),
                        std::vector<int>(3, bad_tok),
                        std::vector<int>(3, bad_tok),
                    };
                    auto out_adapt_fc = engine.generate_tokens_dflash(
                        drafter, ids, max_tokens, 16, SamplerConfig{}, &st_adapt_forced, &adapt_fc,
                        true);
                    if (out_adapt_fc != ref_b16)
                        throw std::runtime_error(
                            "DFlash adaptive forced transition parity mismatch");
                    if (st_adapt_forced.bypass_steps < AdaptiveDraftPolicy::kBypassSteps ||
                        st_adapt_forced.block_transitions < 4)
                        throw std::runtime_error(
                            "DFlash adaptive forced run did not hit bypass transition");
                }
                if (drafter.graph_replays() <= 0)
                    throw std::runtime_error("DFlash HIP Graph did not replay");

                // 4. Forced edge cases: immediate reject (0), mid-block reject (4), full accept (15)
                if (ref_b16.size() >= 20) {
                    std::vector<int> wrong15(15, (ref_b16[1] == 0 ? 1 : 0));
                    std::vector<std::vector<int>> fc_zero{wrong15};
                    DFlashStats sz{};
                    auto oz = engine.generate_tokens_dflash(drafter, ids, int(ref_b16.size()), 16,
                                                            SamplerConfig{}, &sz, &fc_zero);
                    if (oz != ref_b16)
                        throw std::runtime_error("DFlash forced immediate reject parity mismatch");

                    std::vector<int> mid15 = wrong15;
                    for (int k = 0; k < 4; ++k)
                        mid15[size_t(k)] = ref_b16[size_t(1 + k)];
                    mid15[4] = (ref_b16[5] == 0 ? 1 : 0);
                    std::vector<std::vector<int>> fc_mid{mid15};
                    DFlashStats sm{};
                    auto om = engine.generate_tokens_dflash(drafter, ids, int(ref_b16.size()), 16,
                                                            SamplerConfig{}, &sm, &fc_mid);
                    if (om != ref_b16)
                        throw std::runtime_error("DFlash forced mid-block reject parity mismatch");

                    std::vector<int> full15(ref_b16.begin() + 1, ref_b16.begin() + 16);
                    std::vector<std::vector<int>> fc_full{full15};
                    DFlashStats sf{};
                    auto of = engine.generate_tokens_dflash(drafter, ids, int(ref_b16.size()), 16,
                                                            SamplerConfig{}, &sf, &fc_full);
                    if (of != ref_b16)
                        throw std::runtime_error("DFlash forced full accept parity mismatch");
                }

                // 5. Rollback across SWA 2048 ring wrap (prompt=2044 -> cross 2048 with forced reject)
                if (capacity < 2100)
                    throw std::invalid_argument("--capacity >= 2100 required for --test-dflash");
                auto ring_prompt = make_repeated_prompt(ids, 2044);
                engine.reset();
                auto ring_ref = engine.generate_tokens(ring_prompt, 32, SamplerConfig{});
                std::vector<int> ring_bad(15, (ring_ref.size() > 1 && ring_ref[1] == 0 ? 1 : 0));
                if (ring_ref.size() > 6) {
                    ring_bad[0] = ring_ref[1];
                    ring_bad[1] = ring_ref[2];
                    ring_bad[2] = (ring_ref[3] == 0 ? 1 : 0);
                }
                std::vector<std::vector<int>> fc_ring{ring_bad};
                DFlashStats sr{};
                auto ring_df = engine.generate_tokens_dflash(drafter, ring_prompt, 32, 16,
                                                             SamplerConfig{}, &sr, &fc_ring);
                if (ring_df != ring_ref) {
                    auto diff = std::mismatch(ring_df.begin(), ring_df.end(), ring_ref.begin(), ring_ref.end());
                    throw std::runtime_error("DFlash SWA 2048 ring-wrap rollback mismatch at index " +
                                             std::to_string(diff.first - ring_df.begin()));
                }

                // 6. Compare the entire BF16 ring after skipping a full chunk.
                // The extra 17 tokens force an unaligned end and ring wrap.
                int skipped = 0;
                const int n = ((DFlashDrafter::kWindow + chunk - 1) / chunk + 1) * chunk + 17;
                if (capacity > n) {
                    auto prompt = make_repeated_prompt(ids, n);
                    auto capture = [&](bool trim) {
                        engine.reset();
                        drafter.reset();
                        DFlashStats st{};
                        const int interval = n - 17;
                        std::vector<uint8_t> ring;
                        auto snapshot = [&](bool last) {
                            if (!last && engine.prefix_position() != interval)
                                return;
                            if (drafter.ctx_len() != engine.prefix_position())
                                throw std::runtime_error("wrong assistant checkpoint position");
                            const size_t bytes = drafter.kv_cache_bytes();
                            const size_t offset = ring.size();
                            ring.resize(offset + bytes);
                            HIP(hipStreamSynchronize(engine.stream_handle()));
                            HIP(hipMemcpy(ring.data() + offset, drafter.kv_cache_dev(), bytes,
                                          hipMemcpyDeviceToHost));
                        };
                        auto anchor = engine.generate_speculative(
                            &drafter, prompt, 1, 16, SamplerConfig{},
                            {.window_prefill = trim, .checkpoint_tokens = interval}, &st,
                            nullptr, snapshot);
                        if (drafter.ctx_len() != n || ring.size() != 2 * drafter.kv_cache_bytes())
                            throw std::runtime_error("wrong assistant checkpoint count or length");
                        skipped = st.skipped_prefill_tokens;
                        return std::make_pair(std::move(anchor), std::move(ring));
                    };
                    auto full = capture(false);
                    HIP(hipMemset(drafter.kv_cache_dev(), 0xa5, drafter.kv_cache_bytes()));
                    if (capture(true) != full || skipped < chunk)
                        throw std::runtime_error("DFlash window prefill ring mismatch");
                }

                std::cout << "{\"dflash_parity_ok\":true,\"refused_non_greedy\":true"
                          << ",\"block16\":";
                print_dflash_stats_json(std::cout, st16, true);
                std::cout << ",\"block8\":";
                print_dflash_stats_json(std::cout, st8, true);
                std::cout << ",\"block4\":";
                print_dflash_stats_json(std::cout, st4, true);
                std::cout << ",\"adaptive\":";
                print_dflash_stats_json(std::cout, st_adapt, true);
                std::cout << ",\"adaptive_transitions_exact\":true"
                          << ",\"drafter_graph_captures\":" << drafter.graph_captures()
                          << ",\"drafter_graph_replays\":" << drafter.graph_replays()
                          << ",\"ring_wrap_2048_exact\":true"
                          << ",\"ring_wrap_cycles\":" << sr.cycles
                          << ",\"verified_skipped_prefill_tokens\":" << skipped
                          << ",\"forced_cases_exact\":true}\n";
                return 0;
            }

            if (bench_dflash) {
                RunStats base_st{};
                engine.reset();
                auto base_out = engine.generate_tokens(ids, max_tokens, SamplerConfig{}, &base_st);

                DFlashStats df16{};
                auto out16 =
                    engine.generate_tokens_dflash(drafter, ids, max_tokens, 16, SamplerConfig{}, &df16);
                bool eq16 = (out16 == base_out);

                DFlashStats df8{};
                auto out8 =
                    engine.generate_tokens_dflash(drafter, ids, max_tokens, 8, SamplerConfig{}, &df8);
                bool eq8 = (out8 == base_out);

                DFlashStats df_adapt{};
                auto out_adapt = engine.generate_tokens_dflash(drafter, ids, max_tokens, 16,
                                                               SamplerConfig{}, &df_adapt, nullptr,
                                                               true);
                bool eq_adapt = (out_adapt == base_out);

                std::cout << std::fixed << std::setprecision(2)
                          << "{\"standalone\":{\"mode\":\"" << mode_str << "\",\"kv_mode\":\""
                          << kv_mode_str << "\",\"prompt_tokens\":" << base_st.prompt_tokens
                          << ",\"generated_tokens\":" << base_st.generated_tokens
                          << ",\"prefill_ms\":" << base_st.prefill_ms
                          << ",\"decode_ms\":" << base_st.decode_ms
                          << ",\"decode_tok_s\":" << base_st.decode_tok_s
                          << ",\"decode_p50_ms\":" << base_st.decode_p50_ms
                          << ",\"decode_p95_ms\":" << base_st.decode_p95_ms
                          << ",\"peak_vram_mib\":" << (base_st.peak_vram_bytes >> 20)
                          << "},\"dflash_16\":";
                print_dflash_stats_json(std::cout, df16, eq16);
                std::cout << ",\"dflash_8\":";
                print_dflash_stats_json(std::cout, df8, eq8);
                std::cout << ",\"dflash_adaptive\":";
                print_dflash_stats_json(std::cout, df_adapt, eq_adapt);
                std::cout << "}\n";
                return (eq16 && eq8 && eq_adapt) ? 0 : 1;
            }

            DFlashStats dstats{};
            out_ids = engine.generate_speculative(&drafter, ids, max_tokens, draft_block, sampler,
                                                 speculation, &dstats, &stats);
            if (bench) {
                if (sampled_request) {
                    print_bench_json(std::cout, mode_str, capacity, chunk, stats, out_ids,
                                     speculation_json(dstats));
                    return 0;
                }
                print_dflash_stats_json(std::cout, dstats, std::nullopt);
                std::cout << "\n";
                return 0;
            }
            for (size_t i = 0; i < out_ids.size(); ++i) {
                if (i)
                    std::cout << ",";
                std::cout << out_ids[i];
            }
            std::cout << "\n";
            return 0;
        }

        if (prompt_lookup && (sampler.temperature <= 0 || sampler.top_k == 1)) {
            DFlashStats spec{};
            out_ids = engine.generate_speculative(nullptr, ids, max_tokens, draft_block, sampler,
                                                 speculation, &spec, &stats);
            if (bench) {
                print_bench_json(std::cout, mode_str, capacity, chunk, stats, out_ids,
                                 speculation_json(spec));
                return 0;
            }
        } else {
            out_ids = engine.generate_tokens(ids, max_tokens, sampler, &stats);
        }

        if (bench) {
            std::string extra =
                startup_breakdown ? format_startup_json(engine.startup_timing()) : std::string{};
            if (sampled_request && (draft_sampling != DraftSampling::Off || !assistant_path.empty())) {
                DFlashStats spec{};
                spec.fallback_reason = fallback;
                spec.generated_tokens = stats.generated_tokens;
                spec.decode_ms = stats.decode_ms;
                extra += speculation_json(spec);
            }
            print_bench_json(std::cout, mode_str, capacity, chunk, stats, out_ids, extra);
        } else {
            for (size_t i = 0; i < out_ids.size(); ++i) {
                if (i)
                    std::cout << ",";
                std::cout << out_ids[i];
            }
            std::cout << "\n";
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "muse-run error: " << e.what() << '\n';
        return 1;
    }
}
