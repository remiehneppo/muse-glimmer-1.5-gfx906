#pragma once
#include "plan.hpp"
#include "spec_sampling.hpp"
#include "inference_trace.hpp"
#include "vision_layout.hpp"
#include "prefix.hpp"
#include "session_cache.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <exception>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace muse {

// --- Shared host-side runtime & telemetry types ---
struct StartupTiming {
    double open_ms = 0.0;
    double read_ms = 0.0;
    double sha256_ms = 0.0;
    double h2d_ms = 0.0;
    double norms_ms = 0.0;
    double verify_rb_ms = 0.0;
    double repack_ms = 0.0;
    double total_ms = 0.0;
    size_t weight_bytes = 0;
    size_t tensor_count = 0;
    bool verify_sha = false;
    bool direct_io = false;
};

struct RunStats {
    double cold_start_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double ttft_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
    double decode_p50_ms = 0.0;
    double decode_p95_ms = 0.0;
    int prompt_tokens = 0;
    int prefill_tokens_run = 0;
    int generated_tokens = 0;
    int graph_captures = 0;
    int graph_replays = 0;
    int launches_per_decode_step = 0;
    size_t peak_vram_bytes = 0;
    size_t total_vram_bytes = 0;
};

struct SpeculationOptions {
    DraftSampling sampling = DraftSampling::Off;
    bool adaptive_block = false;
    bool record_gpu_events = true;
    bool lookup = false;
    bool cost_policy = false;
    bool window_prefill = false;
    int checkpoint_tokens = 0;
    bool tail_checkpoint = false;
    const std::vector<std::vector<int>> *forced_cycles = nullptr;
};

struct DFlashStats {
    const char *sampling_mode = "off", *fallback_reason = "";
    int accepted_tokens = 0, rejected_tokens = 0, verified_emitted = 0;
    bool timed = false;
    double draft_sample_ms = 0, target_sample_ms = 0, rejection_ms = 0;
    int skipped_prefill_tokens = 0;
    int calibration_cycles = 0;
    double calibration_ms = 0;
    std::array<int, 3> block_cycles{}; // 4, 8, 16
    int lookup_hits = 0, lookup_accepted = 0;
    double lookup_ms = 0;
    const char *source() const {
        if (!lookup_hits)
            return cycles ? "dflash" : "target";
        return cycles == lookup_hits ? "lookup" : "mixed";
    }
    int block_size = 16;
    int prompt_tokens = 0;
    int generated_tokens = 0;
    int cycles = 0;
    int total_proposed = 0;
    int total_accepted_drafts = 0;
    double accept_rate = 0.0;
    double mean_tokens_per_cycle = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double decode_tok_s = 0.0;
    double cycle_p50_ms = 0.0;
    double cycle_p95_ms = 0.0;
    double prefill_commit_ms = 0.0;
    double draft_commit_ms = 0.0;
    double draft_fwd_ms = 0.0;
    double draft_head_ms = 0.0;
    double draft_selector_ms = 0.0;
    double target_verify_ms = 0.0;
    double rollback_ms = 0.0;
    int bypass_steps = 0;
    int block_transitions = 0;
    size_t peak_vram_bytes = 0;
};

// --- Shared checkpoint cadence (single source of truth for --serve & DFlash prefill skip) ---
struct CheckpointCadence {
    int interval = 0;
    bool tail_checkpoint = false;
};

constexpr bool should_save_checkpoint(int pos, int last_chunk_len, int total_prompt_len, int chunk,
                                      bool is_last, CheckpointCadence cadence) {
    if (is_last)
        return true;
    if (cadence.tail_checkpoint && total_prompt_len - pos <= chunk)
        return true;
    if (cadence.interval > 0 &&
        pos / cadence.interval > (pos - last_chunk_len) / cadence.interval)
        return true;
    return false;
}

constexpr int expired_assistant_prefix(int suffix, int chunk, int win, bool allow_skip,
                                       int pos = 0, CheckpointCadence cadence = {}) {
    // Chunks begin at the reused prefix, which need not be chunk-aligned.
    // The extra snapshot observes the ring before the last (possibly short) chunk.
    if (cadence.tail_checkpoint && suffix > chunk)
        suffix = ((suffix - 1) / chunk) * chunk;
    if (cadence.interval > 0) {
        // The server saves after the chunk crossing an absolute interval.
        const int distance = cadence.interval - pos % cadence.interval;
        const int64_t boundary = int64_t((distance - 1) / chunk + 1) * chunk;
        if (boundary < suffix)
            suffix = int(boundary);
    }
    return !allow_skip || suffix <= win ? 0 : (suffix - win) / chunk * chunk;
}

// --- JSONL request/response codec (host-testable) ---
inline int parse_strict_int(const std::string &val, const char *label) {
    if (val.empty())
        throw std::invalid_argument(std::string("invalid ") + label);
    size_t idx = 0;
    int v = std::stoi(val, &idx);
    if (idx != val.size())
        throw std::invalid_argument(std::string("invalid ") + label + ": " + val);
    return v;
}

inline float parse_strict_float(const std::string &val, const char *label) {
    if (val.empty())
        throw std::invalid_argument(std::string("invalid ") + label);
    size_t idx = 0;
    float v = std::stof(val, &idx);
    if (idx != val.size())
        throw std::invalid_argument(std::string("invalid ") + label + ": " + val);
    return v;
}

inline uint64_t parse_strict_u64(const std::string &val, const char *label) {
    if (val.empty() || val.front() == '-' || val.front() == '+')
        throw std::invalid_argument(std::string("invalid ") + label + ": " + val);
    size_t idx = 0;
    uint64_t v = std::stoull(val, &idx);
    if (idx != val.size())
        throw std::invalid_argument(std::string("invalid ") + label + ": " + val);
    return v;
}

inline std::vector<int> parse_ids(const std::string &s) {
    if (s.empty())
        throw std::invalid_argument("empty token ID list");
    std::vector<int> ids;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        const auto first = item.find_first_not_of(" \t\r\n");
        if (first == std::string::npos)
            throw std::invalid_argument("empty item in token ID list");
        const auto last = item.find_last_not_of(" \t\r\n");
        ids.push_back(parse_strict_int(item.substr(first, last - first + 1), "token ID"));
    }
    if (ids.empty())
        throw std::invalid_argument("empty token ID list");
    return ids;
}

// Single-pass flat JSON object parser: respects strings/escapes and ,/: boundaries,
// rejects duplicates and malformed syntax. Returns raw values (strings keep quotes).
inline std::map<std::string, std::string> parse_flat_json(const std::string &line) {
    size_t i = line.find_first_not_of(" \t\r\n");
    if (i == std::string::npos || line[i++] != '{')
        throw std::invalid_argument("malformed JSON object");
    std::map<std::string, std::string> out;
    auto skip_ws = [&] { while (i < line.size() && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r' || line[i] == '\n')) ++i; };
    auto parse_str = [&]() -> std::string {
        if (i >= line.size() || line[i] != '"') throw std::invalid_argument("expected JSON string");
        size_t start = i++;
        while (i < line.size()) {
            char c = line[i++];
            if (c == '\\') { if (i < line.size()) ++i; }
            else if (c == '"') return line.substr(start, i - start);
        }
        throw std::invalid_argument("unterminated JSON string");
    };
    skip_ws();
    if (i < line.size() && line[i] == '}') { ++i; skip_ws(); if (i != line.size()) throw std::invalid_argument("trailing data after JSON object"); return out; }
    while (true) {
        skip_ws();
        std::string key = parse_str();
        if (key.size() < 2 || key.front() != '"' || key.back() != '"')
            throw std::invalid_argument("invalid JSON key");
        key = key.substr(1, key.size() - 2);
        if (out.count(key)) throw std::invalid_argument("duplicate JSON key: " + key);
        skip_ws();
        if (i >= line.size() || line[i++] != ':') throw std::invalid_argument("expected ':' in JSON object");
        skip_ws();
        if (i >= line.size()) throw std::invalid_argument("missing JSON value");
        std::string value;
        if (line[i] == '"') value = parse_str();
        else if (line[i] == '[' || line[i] == '{') {
            char open = line[i], close = open == '[' ? ']' : '}';
            size_t depth = 0; size_t start = i;
            while (i < line.size()) { char c = line[i++]; if (c == '\\') { if (i < line.size()) ++i; } else if (c == '"') { while (i < line.size() && line[i] != '"') { if (line[i] == '\\' && i + 1 < line.size()) ++i; ++i; } if (i < line.size()) ++i; } else if (c == open) ++depth; else if (c == close) { if (--depth == 0) break; } }
            if (depth != 0) throw std::invalid_argument("unterminated JSON array/object");
            value = line.substr(start, i - start);
        } else {
            size_t start = i;
            while (i < line.size() && line[i] != ',' && line[i] != '}' && line[i] != ' ' && line[i] != '\t' && line[i] != '\r' && line[i] != '\n') ++i;
            if (i == start) throw std::invalid_argument("empty JSON value");
            value = line.substr(start, i - start);
        }
        out.emplace(std::move(key), std::move(value));
        skip_ws();
        if (i >= line.size()) throw std::invalid_argument("unterminated JSON object");
        if (line[i] == ',') { ++i; skip_ws(); if (i < line.size() && line[i] == '}') throw std::invalid_argument("trailing comma in JSON object"); continue; }
        if (line[i] == '}') { ++i; break; }
        throw std::invalid_argument("expected ',' or '}' in JSON object");
    }
    skip_ws();
    if (i != line.size()) throw std::invalid_argument("trailing data after JSON object");
    return out;
}

inline std::optional<std::string> json_field_raw(const std::string &line, const char *key) {
    auto fields = parse_flat_json(line);
    auto it = fields.find(key);
    return it == fields.end() ? std::nullopt : std::optional<std::string>(it->second);
}

inline std::vector<int> extract_json_int_array(const std::string &line, const char *key) {
    auto raw = json_field_raw(line, key);
    if (!raw || raw->front() != '[' || raw->back() != ']')
        throw std::invalid_argument("missing or invalid token array");
    return parse_ids(raw->substr(1, raw->size() - 2));
}

inline bool extract_json_number_str(const std::string &line, const char *key, std::string &out) {
    auto raw = json_field_raw(line, key);
    if (!raw) return false;
    out = *raw;
    return true;
}

inline std::optional<bool> json_bool_field(const std::string &line, const char *key) {
    auto raw = json_field_raw(line, key);
    if (!raw) return std::nullopt;
    if (*raw == "true") return true;
    if (*raw == "false") return false;
    throw std::invalid_argument(std::string("invalid boolean for ") + key);
}

// --serve permits '.' for direct CLI/script callers; the HTTP gateway restricts tighter.
inline std::string validate_serve_id(const std::string &raw) {
    if (raw.size() < 3 || raw.size() > 130 || raw.front() != '"' || raw.back() != '"')
        throw std::invalid_argument("invalid identifier");
    auto value = raw.substr(1, raw.size() - 2);
    for (unsigned char c : value)
        if (!std::isalnum(c) && c != '-' && c != '_' && c != '.')
            throw std::invalid_argument("invalid identifier");
    return value;
}

struct ServeRequest {
    std::vector<uint8_t> rgb;
    std::string workspace_id = "default";
    std::string session_id = "default";
    std::string request_id;
    std::string clear_cache;
    bool trace_layers = false;
    bool stream = false;
    bool token_ack = false;
    bool reset = false;
    std::vector<int> ids;
    int max_tokens = 0;
    SamplerConfig sampler{};
    bool seeded = false;
};

inline std::optional<std::string> json_field_from(const std::map<std::string, std::string> &fields, const char *key) {
    auto it = fields.find(key);
    return it == fields.end() ? std::nullopt : std::optional<std::string>(it->second);
}
inline std::vector<int> extract_json_int_array_from(const std::map<std::string, std::string> &fields, const char *key) {
    auto raw = json_field_from(fields, key);
    if (!raw || raw->front() != '[' || raw->back() != ']')
        throw std::invalid_argument("missing or invalid token array");
    return parse_ids(raw->substr(1, raw->size() - 2));
}
inline bool extract_json_number_str_from(const std::map<std::string, std::string> &fields, const char *key, std::string &out) {
    auto raw = json_field_from(fields, key);
    if (!raw) return false;
    out = *raw;
    return true;
}
inline std::optional<bool> json_bool_field_from(const std::map<std::string, std::string> &fields, const char *key) {
    auto raw = json_field_from(fields, key);
    if (!raw) return std::nullopt;
    if (*raw == "true") return true;
    if (*raw == "false") return false;
    throw std::invalid_argument(std::string("invalid boolean for ") + key);
}
inline bool get_field_from(const std::map<std::string, std::string> &fields, const char *key, std::string &out) {
    auto raw = json_field_from(fields, key);
    if (!raw) return false;
    out = *raw;
    return true;
}
inline ServeRequest parse_serve_request(const std::map<std::string, std::string> &fields,
                                        int default_max_tokens,
                                        const SamplerConfig &default_sampler) {
    ServeRequest req{};
    auto field = [&](const char *key, std::string fallback) {
        std::string raw;
        if (!extract_json_number_str_from(fields, key, raw))
            return fallback;
        return validate_serve_id(raw);
    };
    req.workspace_id = field("workspace_id", "default");
    req.session_id = field("session_id", "default");
    req.request_id = field("request_id", "");
    req.clear_cache = field("clear_cache", "");
    // Token-ack handling uses the poll-based ack_reader when provided, else
    // the legacy istream fallback below.
    std::string val;
    req.trace_layers = json_bool_field_from(fields, "trace_layers").value_or(false);
    req.stream = json_bool_field_from(fields, "stream").value_or(false);
    req.token_ack = req.stream && json_bool_field_from(fields, "token_ack").value_or(false);
    req.reset = json_bool_field_from(fields, "reset").value_or(false);
    if (!req.clear_cache.empty())
        return req;
    req.ids = extract_json_int_array_from(fields, "ids");
    const bool framed = extract_json_number_str_from(fields, "rgb_frames", val);
    if (framed || extract_json_number_str_from(fields, "rgb", val)) {
        constexpr size_t frame = 448 * 448 * 3 * 2;
        constexpr size_t max_hex = 2 * vision::max_images * (4 + vision::max_tokens * vision::token_bytes);
        if (val.size() <= 2 || val.size() % 2 || val.size() > max_hex + 2 ||
            (!framed && ((val.size()-2) % frame || val.size() > 4*frame+2)) ||
            val.front() != '"' || val.back() != '"')
            throw std::invalid_argument("invalid RGB size");
        auto digit = [](char c) {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            throw std::invalid_argument("invalid RGB hex");
        };
        req.rgb.reserve((val.size() - 2) / 2 + (framed ? 0 : 4 * ((val.size() - 2) / frame)));
        for (size_t i = 1; i < val.size() - 1; i += 2) {
            if (!framed && (i-1) % frame == 0)
                req.rgb.insert(req.rgb.end(), {16, 0, 16, 0});
            req.rgb.push_back(uint8_t(digit(val[i]) * 16 + digit(val[i+1])));
        }
        (void)vision::frames(req.rgb);
    }
    req.max_tokens = default_max_tokens;
    if (extract_json_number_str_from(fields, "max_tokens", val))
        req.max_tokens = parse_strict_int(val, "max_tokens");
    req.sampler = default_sampler;
    if (extract_json_number_str_from(fields, "temp", val))
        req.sampler.temperature = parse_strict_float(val, "temp");
    if (extract_json_number_str_from(fields, "top_k", val))
        req.sampler.top_k = parse_strict_int(val, "top_k");
    if (extract_json_number_str_from(fields, "top_p", val))
        req.sampler.top_p = parse_strict_float(val, "top_p");
    req.seeded = extract_json_number_str_from(fields, "seed", val);
    if (req.seeded)
        req.sampler.seed = parse_strict_u64(val, "seed");
    if (!std::isfinite(req.sampler.temperature) || !std::isfinite(req.sampler.top_p))
        throw std::invalid_argument("nonfinite sampling parameter");
    return req;
}

inline ServeRequest parse_serve_request(const std::string &line, int default_max_tokens,
                                        const SamplerConfig &default_sampler) {
    return parse_serve_request(parse_flat_json(line), default_max_tokens, default_sampler);
}

inline std::string format_startup_json(const StartupTiming &st) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2) << ",\"startup\":{\"open_ms\":" << st.open_ms
       << ",\"read_ms\":" << st.read_ms << ",\"sha256_ms\":" << st.sha256_ms
       << ",\"h2d_ms\":" << st.h2d_ms << ",\"norms_ms\":" << st.norms_ms
       << ",\"verify_rb_ms\":" << st.verify_rb_ms << ",\"repack_ms\":" << st.repack_ms
       << ",\"total_ms\":" << st.total_ms << ",\"weight_bytes\":" << st.weight_bytes
       << ",\"tensor_count\":" << st.tensor_count
       << ",\"verify_sha\":" << (st.verify_sha ? "true" : "false")
       << ",\"direct_io\":" << (st.direct_io ? "true" : "false") << "}";
    return os.str();
}

inline std::string speculation_json(const DFlashStats &st) {
    std::ostringstream os;
    os << ",\"spec_sampling_mode\":\"" << st.sampling_mode << "\""
       << ",\"spec_fallback_reason\":\"" << st.fallback_reason << "\""
       << ",\"draft_sample_ms\":" << (st.timed ? std::to_string(st.draft_sample_ms) : "null")
       << ",\"target_sample_ms\":" << (st.timed ? std::to_string(st.target_sample_ms) : "null")
       << ",\"rejection_ms\":" << (st.timed ? std::to_string(st.rejection_ms) : "null")
       << ",\"accepted_tokens\":" << st.accepted_tokens
       << ",\"rejected_tokens\":" << st.rejected_tokens
       << ",\"verified_emitted\":" << st.verified_emitted
       << ",\"standalone_tokens\":" << std::max(0, st.generated_tokens - 1 - st.verified_emitted)
       << ",\"tokens_per_cycle\":" << double(st.verified_emitted) / std::max(1, st.cycles)
       << ",\"spec_ms_per_token\":" << st.decode_ms / std::max(1, st.generated_tokens - 1)
       << ",\"spec_speedup\":null"
       << ",\"lookup_hits\":" << st.lookup_hits
       << ",\"lookup_accepted\":" << st.lookup_accepted
       << ",\"calibration_cycles\":" << st.calibration_cycles
       << ",\"calibration_ms\":" << st.calibration_ms
       << ",\"block_cycles\":{\"4\":" << st.block_cycles[0] << ",\"8\":" << st.block_cycles[1]
       << ",\"16\":" << st.block_cycles[2] << "}"
       << ",\"lookup_ms\":" << st.lookup_ms
       << ",\"verify_ms\":" << (st.timed ? std::to_string(st.target_verify_ms) : "null")
       << ",\"draft_source\":\"" << st.source() << "\""
       << ",\"ms_per_emitted_token\":" << st.decode_ms / std::max(1, st.generated_tokens - 1);
    return os.str();
}

inline void print_bench_json(std::ostream &os, const std::string &mode_str, int capacity, int chunk,
                             const RunStats &stats, const std::vector<int> &out_ids,
                             const std::string &extra = {}) {
    os << std::fixed << std::setprecision(2)
       << "{\"mode\":\"" << mode_str << "\",\"capacity\":" << capacity
       << ",\"chunk\":" << chunk << ",\"prompt_tokens\":" << stats.prompt_tokens
       << ",\"prefill_tokens_run\":" << stats.prefill_tokens_run
       << ",\"generated_tokens\":" << stats.generated_tokens
       << ",\"cold_start_ms\":" << stats.cold_start_ms
       << ",\"ttft_ms\":" << stats.ttft_ms
       << ",\"prefill_tok_s\":" << stats.prefill_tok_s
       << ",\"decode_ms\":" << stats.decode_ms
       << ",\"decode_tok_s\":" << stats.decode_tok_s
       << ",\"decode_p50_ms\":" << stats.decode_p50_ms
       << ",\"decode_p95_ms\":" << stats.decode_p95_ms
       << ",\"graph_captures\":" << stats.graph_captures
       << ",\"graph_replays\":" << stats.graph_replays
       << ",\"launches_per_decode_step\":" << stats.launches_per_decode_step
       << ",\"peak_vram_mib\":" << (stats.peak_vram_bytes >> 20)
       << ",\"total_vram_mib\":" << (stats.total_vram_bytes >> 20) << extra
       << ",\"out_ids\":[";
    for (size_t i = 0; i < out_ids.size(); ++i) {
        if (i)
            os << ",";
        os << out_ids[i];
    }
    os << "]}\n";
}

// --- ServeEnginePort seam & host-testable SessionCoordinator ---
template <class E, class T>
concept ServeEnginePort =
    requires(E &e, const E &ce, T &t, std::span<const int> ids, const SessionCache::State &state,
             int limit, int block, const SamplerConfig &sampler, const SpeculationOptions &opts,
             DFlashStats *df_st, RunStats *run_st, std::function<void(bool)> ckpt,
             std::function<bool(int)> emit) {
        { ce.prefix_key() } -> std::same_as<PrefixKey>;
        { ce.prefix_position() } -> std::convertible_to<int>;
        { ce.active_prefix() } -> std::same_as<const PrefixState &>;
        { ce.has_drafter() } -> std::convertible_to<bool>;
        { ce.drafter_aligned() } -> std::convertible_to<bool>;
        e.prepare_vision(ids, std::vector<uint8_t>{});
        e.clear_vision();
        e.sync_stream();
        e.reset_all();
        e.reset_drafter();
        e.reset_sampler();
        { e.rewind_target_tail(ids) } -> std::convertible_to<bool>;
        { e.snapshot_for_cache(t) } -> std::same_as<SessionCache::State>;
        e.restore_from_cache(state, t);
        {
            e.generate_speculative_turn(ids, limit, block, sampler, opts, df_st, run_st, ckpt, emit)
        } -> std::same_as<std::vector<int>>;
        { e.generate_turn(ids, limit, sampler, run_st, ckpt, emit) } -> std::same_as<std::vector<int>>;
        { ce.startup_timing() } -> std::same_as<const StartupTiming &>;
    };

struct ServeCoordinatorConfig {
    std::string mode_str = "grouped";
    int capacity = 8192;
    int chunk = 512;
    int default_max_tokens = 512;
    SamplerConfig default_sampler{};
    bool cache_enabled = false;
    int min_tokens = 512;
    CheckpointCadence cadence{};
    bool serve_draft_adaptive = true;
    int serve_draft_block = 16;
    bool prompt_lookup = false;
    bool cost_policy = false;
    bool agent_checkpoints = false;
    bool trace_layers = false;
    bool profile_draft = false;
    bool startup_breakdown = false;
    SpeculationOptions speculation{};
};

// Deep host-testable --serve session coordinator: owns JSONL codec, workspace/session
// affinity, rewind/cache arbitration, checkpoint cadence, and explicit error recovery.
template <class Engine, KvTierPort Transfer>
    requires ServeEnginePort<Engine, Transfer>
class SessionCoordinator {
  public:
    SessionCoordinator(Engine &engine, Transfer &transfer, SessionCache cache,
                       ServeCoordinatorConfig cfg)
        : engine_(engine), transfer_(transfer), owned_cache_(std::move(cache)), cache_(*owned_cache_), cfg_(std::move(cfg)) {}

    SessionCoordinator(Engine &engine, Transfer &transfer, std::reference_wrapper<SessionCache> cache,
                       ServeCoordinatorConfig cfg)
        : engine_(engine), transfer_(transfer), cache_(cache.get()), cfg_(std::move(cfg)) {}

    SessionCache &cache() { return cache_; }
    const std::string &active_workspace() const { return active_ws_; }
    const std::string &active_session() const { return active_session_; }
    int saved_position() const { return saved_; }

    bool handle_line(const std::string &line, std::ostream &out, std::ostream &err,
                     const std::function<bool()> &is_cancelled = {},
                     std::istream *acks = nullptr,
                     const std::function<bool(std::string &)> &ack_reader = nullptr) {
        std::string parsed_request_id;
        if (line.find_first_not_of(" \t\r") == std::string::npos)
            return false;
        std::map<std::string, std::string> fields;
        std::exception_ptr parse_err;
        try {
            fields = parse_flat_json(line);
            if (auto it = fields.find("request_id"); it != fields.end())
                parsed_request_id = validate_serve_id(it->second);
        } catch (const std::exception &) {
            if (parse_err == nullptr)
                parse_err = std::current_exception();
            /* error path below reports generically */
        }
        auto cancelled = [&] { return is_cancelled && is_cancelled(); };
        using Clock = std::chrono::steady_clock;
        auto elapsed = [](auto start) {
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        };
        bool touched_engine = false;
        try {
            if (parse_err)
                std::rethrow_exception(parse_err);
            const ServeRequest req =
                parse_serve_request(fields, cfg_.default_max_tokens, cfg_.default_sampler);
            if (req.token_ack && !acks && !ack_reader)
                throw std::invalid_argument("no token acknowledgement stream");
            InferenceTrace trace(cfg_.trace_layers || req.trace_layers, req.request_id);
            if (!req.clear_cache.empty()) {
                if (req.clear_cache == "all")
                    cache_.clear();
                else if (req.clear_cache == "workspace")
                    cache_.clear(req.workspace_id);
                else if (req.clear_cache == "session")
                    cache_.clear(req.workspace_id, req.session_id);
                else
                    throw std::invalid_argument("unknown clear scope");
                if (req.clear_cache == "all" ||
                    (req.workspace_id == active_ws_ &&
                     (req.clear_cache == "workspace" || req.session_id == active_session_))) {
                    engine_.reset_all();
                    saved_ = 0;
                }
                out << "{\"ok\":true,\"cache_bytes\":" << cache_.used() << "}" << std::endl;
                return true;
            }
            if (req.max_tokens < 1)
                throw std::invalid_argument("max_tokens must be >= 1");
            if (!std::isfinite(req.sampler.temperature) || req.sampler.temperature < 0.0f ||
                req.sampler.top_k < 0 || !std::isfinite(req.sampler.top_p) ||
                req.sampler.top_p <= 0.0f || req.sampler.top_p > 1.0f) {
                throw std::invalid_argument("invalid sampling parameter");
            }
            Plan(cfg_.capacity, cfg_.chunk).validate(0, req.ids, req.max_tokens);
            touched_engine = true;
            if (req.reset) {
                cache_.clear(req.workspace_id, req.session_id);
                if (req.workspace_id == active_ws_ && req.session_id == active_session_) {
                    engine_.reset_all();
                    saved_ = 0;
                }
            }

            double save_ms = 0, restore_ms = 0;
            const auto key = engine_.prefix_key();
            auto save = [&] {
                int n = engine_.prefix_position();
                if (!cfg_.cache_enabled || n < cfg_.min_tokens || n == saved_)
                    return;
                // Forward enqueues HIP work asynchronously. Attribute the wait to prefill.
                engine_.sync_stream();
                auto start = Clock::now();
                cache_.save(active_ws_, active_session_, key,
                            engine_.snapshot_for_cache(transfer_), transfer_);
                saved_ = n;
                save_ms += elapsed(start);
            };

            auto start = Clock::now();
            const auto &current = engine_.active_prefix();
            // Image placeholders are identical across images. Never restore or
            // publish an image prefix under a text-only cache key.
            const bool image = !req.rgb.empty();
            bool compatible = !image && req.workspace_id == active_ws_ &&
                              req.session_id == active_session_ &&
                              extends(req.ids, current.ids()) &&
                              (req.ids.size() != current.ids().size() || current.has_logits());
            // A single local agent can revise the final prompt chunk in place.
            // Restored snapshots and speculative KV have different lifetimes.
            if (!image && !compatible && !req.reset && !cfg_.cache_enabled && !engine_.has_drafter() &&
                req.workspace_id == active_ws_ && req.session_id == active_session_) {
                compatible = engine_.rewind_target_tail(req.ids);
            }
            if (compatible && cfg_.cache_enabled && current.position() < int(req.ids.size())) {
                compatible = cache_.matched(req.workspace_id, key, req.ids) <= current.position();
            }
            if (!compatible || req.reset) {
                save();
                engine_.reset_all();
                saved_ = 0;
                if (!image && cfg_.cache_enabled && !req.reset) {
                    auto begin = Clock::now();
                    try {
                        auto hit = cache_.restore(req.workspace_id, key, req.ids, transfer_,
                                                  req.session_id);
                        if (hit) {
                            engine_.restore_from_cache(*hit, transfer_);
                            saved_ = engine_.prefix_position();
                        }
                    } catch (const std::exception &e) {
                        err << "KV restore failed: " << e.what() << '\n';
                        engine_.reset_all();
                    }
                    restore_ms = elapsed(begin);
                }
            }
            if (image)
                engine_.prepare_vision(req.ids, req.rgb);
            active_ws_ = req.workspace_id;
            active_session_ = req.session_id;
            if (req.seeded && (cfg_.cache_enabled || !req.request_id.empty()))
                engine_.reset_sampler();
            const double setup_ms = elapsed(start);

            auto checkpoint_cb = [&](bool last) {
                if (cancelled())
                    throw std::runtime_error("cancelled");
                if (image) return;
                const int n = engine_.prefix_position();
                const int last_chunk = engine_.active_prefix().schedule().back();
                if (should_save_checkpoint(n, last_chunk, int(req.ids.size()), cfg_.chunk, last,
                                           cfg_.cadence)) {
                    save();
                }
            };
            auto emit_cb = [&](int token) {
                if (cancelled())
                    return false;
                if (req.stream)
                    out << "{\"request_id\":\"" << req.request_id << "\",\"token\":" << token
                        << (req.token_ack ? ",\"ack\":true}" : "}") << std::endl;
                // The gateway alone can recognize text stops across tokenizer boundaries.
                if (req.token_ack) {
                    std::string ack;
                    bool ok = ack_reader ? ack_reader(ack) : (acks && std::getline(*acks, ack));
                    if (ok && cancelled()) return false;
                    if (!ok) return false;
                    if (ack == "stop") return false;
                    if (ack != "next") throw std::invalid_argument("invalid token acknowledgement");
                }
                return !cancelled();
            };

            const bool req_greedy = req.sampler.greedy();
            const int needed_chunk = cfg_.serve_draft_adaptive ? 16 : cfg_.serve_draft_block;
            RunStats st{};
            DFlashStats df_st{};
            const char *reason = dflash_fallback(
                req.sampler, cfg_.speculation.sampling, engine_.has_drafter(), cfg_.chunk,
                needed_chunk, image, !engine_.prefix_position() || engine_.drafter_aligned());
            const bool use_dflash = !*reason;
            df_st.fallback_reason = reason;
            std::vector<int> out_ids;
            const bool speculate =
                use_dflash ||
                (!image && cfg_.prompt_lookup && !engine_.has_drafter() && req_greedy &&
                 cfg_.chunk >= needed_chunk);
            if (speculate) {
                SpeculationOptions spec_opts = cfg_.speculation;
                spec_opts.checkpoint_tokens = cfg_.cache_enabled ? cfg_.cadence.interval : 0;
                spec_opts.tail_checkpoint = cfg_.cache_enabled && cfg_.cadence.tail_checkpoint;
                out_ids = engine_.generate_speculative_turn(
                    req.ids, req.max_tokens, cfg_.serve_draft_block, req.sampler, spec_opts,
                    &df_st, &st, checkpoint_cb, emit_cb);
            } else {
                if (engine_.has_drafter())
                    engine_.reset_drafter();
                out_ids = engine_.generate_turn(req.ids, req.max_tokens, req.sampler, &st,
                                                  checkpoint_cb, emit_cb);
            }
            // A one-token turn (also EOS or callback stop) consumes a draw
            // without forwarding another token. Refresh the checkpoint on switch.
            if (!req_greedy && !out_ids.empty() && saved_ == engine_.prefix_position())
                saved_ = 0;
            if (image) {
                engine_.clear_vision();
                engine_.reset_all();
                saved_ = 0;
            }
            st.ttft_ms += setup_ms;
            const double suffix_ms = std::max(0., st.ttft_ms - save_ms - restore_ms);
            std::ostringstream extra;
            if (cfg_.cache_enabled || req.stream || !req.request_id.empty()) {
                extra << ",\"request_id\":\"" << req.request_id
                      << "\",\"cache_bytes\":" << cache_.used()
                      << ",\"vram_cache_bytes\":" << cache_.vram_used()
                      << ",\"vram_hits\":" << cache_.vram_hits()
                      << ",\"ram_hits\":" << cache_.ram_hits()
                      << ",\"vram_demotions\":" << cache_.demotions()
                      << ",\"evictions\":" << cache_.evictions() << ",\"save_ms\":" << save_ms
                      << ",\"suffix_ms\":" << suffix_ms << ",\"restore_ms\":" << restore_ms
                      << ",\"cached_tokens\":" << st.prompt_tokens - st.prefill_tokens_run;
            }
            if (!speculate) {
                df_st.decode_ms = st.decode_ms;
                df_st.generated_tokens = st.generated_tokens;
            }
            if (cfg_.prompt_lookup || cfg_.cost_policy || cfg_.agent_checkpoints ||
                cfg_.profile_draft || engine_.has_drafter() || cfg_.speculation.sampling != DraftSampling::Off) {
                extra << speculation_json(df_st)
                      << ",\"recomputed_tokens\":" << st.prefill_tokens_run
                      << ",\"checkpoint_restore_ms\":" << restore_ms;
            }
            if (cfg_.profile_draft && use_dflash) {
                extra << ",\"draft_fwd_ms\":" << df_st.draft_fwd_ms
                      << ",\"draft_head_ms\":" << df_st.draft_head_ms
                      << ",\"draft_selector_ms\":" << df_st.draft_selector_ms
                      << ",\"rollback_ms\":" << df_st.rollback_ms
                      << ",\"prefill_commit_ms\":" << df_st.prefill_commit_ms
                      << ",\"decode_commit_ms\":" << df_st.draft_commit_ms - df_st.prefill_commit_ms;
            }
            if (use_dflash) {
                extra << ",\"dflash\":true,\"dflash_cycles\":" << df_st.cycles
                      << ",\"dflash_accept_rate\":" << df_st.accept_rate
                      << ",\"dflash_mean_tokens_per_cycle\":" << df_st.mean_tokens_per_cycle
                      << ",\"dflash_block_transitions\":" << df_st.block_transitions
                      << ",\"dflash_bypass_steps\":" << df_st.bypass_steps
                      << ",\"dflash_skipped_prefill_tokens\":" << df_st.skipped_prefill_tokens;
            }
            if (cfg_.startup_breakdown)
                extra << format_startup_json(engine_.startup_timing());
            print_bench_json(out, cfg_.mode_str, cfg_.capacity, cfg_.chunk, st, out_ids,
                             extra.str());
            out.flush();
            return true;
        } catch (const std::exception &e) {
            if (touched_engine) {
                engine_.clear_vision();
                engine_.reset_all();
                saved_ = 0;
            }
            err << "request failed: " << e.what() << '\n';
            out << "{\"error\":\"" << (cancelled() ? "cancelled" : "invalid request or generation failure") << "\"" << (parsed_request_id.empty() ? "" : ",\"request_id\":\"" + parsed_request_id + "\"") << "}" << std::endl;
            return true;
        }
    }

  private:
    Engine &engine_;
    Transfer &transfer_;
    std::optional<SessionCache> owned_cache_;
    SessionCache &cache_;
    ServeCoordinatorConfig cfg_;
    std::string active_ws_;
    std::string active_session_;
    int saved_ = 0;
};

} // namespace muse
