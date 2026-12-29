#pragma once
#include "container.hpp"
#include "device.hpp"
#include "dflash.hpp"
#include "dispatch_gemm.hpp"
#include "engine_kernels.hpp"
#include "hip_bench.hpp"
#include "kv_q4_kernels.hpp"
#include "lora.hpp"
#include "lora_kernels.hpp"
#include "prefill_attention.hpp"
#include "sparse_audit.hpp"
#include "prefix.hpp"
#include "prompt_lookup.hpp"
#include "wave_attention.hpp"
#include "weight_upload.hpp"
#include "workspace.hpp"
#include "session_cache.hpp"
#include "kv_transfer.hpp"
#include <functional>
#include <memory>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace muse {

struct SamplerConfig {
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    uint64_t seed = 906;
};

struct LayerWeights {
    const uint32_t *qkvg_codes = nullptr;
    const Params *qkvg_meta = nullptr;
    const uint32_t *o_codes = nullptr;
    const Params *o_meta = nullptr;
    const uint32_t *gate_up_codes = nullptr;
    const Params *gate_up_meta = nullptr;
    const uint32_t *down_codes = nullptr;
    const Params *down_meta = nullptr;
    const float *in_norm = nullptr;
    const float *post_attn_norm = nullptr;
    const float *pre_ffn_norm = nullptr;
    const float *post_ffn_norm = nullptr;
};

struct TraceData {
    int m = 0;
    std::vector<int> layers_to_trace{0, 1, 2, 3, 48, 51};
    // Key -> flat float32 vector
    std::map<std::string, std::vector<float>> tensors;
    std::vector<float> final_norm;
    std::vector<float> logits;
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

struct LayerOpProfile {
    double in_norm_us = 0.0;
    double qkvg_us = 0.0;
    double qkv_rope_us = 0.0;
    double attn_us = 0.0;
    double splitk_us = 0.0;
    double a8_us = 0.0;
    double o_us = 0.0;
    double post_attn_us = 0.0;
    double pre_ffn_us = 0.0;
    double gate_up_us = 0.0;
    double swiglu_us = 0.0;
    double down_us = 0.0;
    double post_ffn_us = 0.0;
    double sum_us = 0.0;
};

struct DecodeProfile {
    std::string mode;
    int pos = 0;
    int steps = 0;
    AttentionSplits op_splits{1, 1};
    int launches_per_step = 0;
    bool fused = false;
    bool hip_graph = false;
    double embed_us = 0.0;
    LayerOpProfile local_l0{};
    LayerOpProfile global_l3{};
    double final_norm_us = 0.0;
    double lm_head_us = 0.0;
    double softcap_us = 0.0;
    double sample_us = 0.0;
    double projected_52_op_ms = 0.0;
    double gpu_mean_ms = 0.0;
    double gpu_p50_ms = 0.0;
    double gpu_p95_ms = 0.0;
    double wall_mean_ms = 0.0;
    double wall_p50_ms = 0.0;
    double wall_p95_ms = 0.0;
    double host_gap_ms = 0.0;
    double decode_tok_s = 0.0;
};

struct SpeculationOptions {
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

class MuseEngine {
    Plan plan_;
    KvMode kv_mode_;
    const bool adaptive_split_k_;
    bool qk_int8_ = false;
    std::unique_ptr<SparseScratch> sparse_;
    int inv_shift_ = kInvShiftDefault;
    int sparse_audit_pos_ = -1;
    bool fuse_gate_up_ = false;
    bool inv_compact_ = false;
    Stream stream_;
    // Graph replay writes one ID before the host observes stream completion.
    // Keep the mapping stable for the engine lifetime, including graph recapture.
    std::unique_ptr<int32_t, decltype(&hipHostFree)> host_token_{nullptr, hipHostFree};
    int32_t *mapped_token_ = nullptr;
    Buffer d_weights_;
    Buffer d_norms_;
    Buffer d_kv_;
    Buffer d_vram_cache_;
    Buffer d_scratch_;
    Buffer d_sample_vals_;
    Buffer d_sample_ids_;
    Buffer d_dflash_taps_;
    Buffer d_dflash_swa_backup_;
    Buffer d_dflash_batch_vals_;
    Buffer d_dflash_batch_ids_;
    Buffer d_dflash_batch_preds_;
    PinnedBuffer h_dflash_drafts_;
    PinnedBuffer h_dflash_preds_;
    Buffer d_lora_low_;
    WorkspacePlan ws_;
    PrefixState prefix_;

    const LoraAdapter *lora_ = nullptr;
    float lora_strength_ = 0.0f;
    float lora_scale_ = 0.0f;

    const uint32_t *embed_codes_ = nullptr;
    const Params *embed_meta_ = nullptr;
    const uint32_t *lm_head_codes_ = nullptr;
    const Params *lm_head_meta_ = nullptr;
    const float *final_norm_ = nullptr;
    std::array<LayerWeights, WorkspacePlan::kLayers> layers_{};

    std::string model_revision_;
    StartupTiming startup_timing_{};
    double cold_start_ms_ = 0.0;
    size_t peak_vram_bytes_ = 0;
    size_t total_vram_bytes_ = 0;
    uint64_t rng_seed_ = 906;
    bool rng_initialized_ = false;

    struct DecodeGraphKey {
        KvMode kv_mode;
        AttentionSplits splits;
        bool fused_greedy;
        bool greedy;
        int top_k;
        float temp;
        float top_p;
        const LoraAdapter *lora;
        float lora_scale;
        bool operator==(const DecodeGraphKey &) const = default;
    };
    hipGraphExec_t decode_graph_exec_ = nullptr;
    std::optional<DecodeGraphKey> decode_graph_key_;
    bool hip_graph_enabled_ = true;
    bool hip_graph_failed_ = false;
    int graph_captures_ = 0;
    int graph_replays_ = 0;

    void invalidate_graph() {
        if (decode_graph_exec_) {
            (void)hipGraphExecDestroy(decode_graph_exec_);
            decode_graph_exec_ = nullptr;
        }
        decode_graph_key_.reset();
    }

    static float bf16_to_f32(uint16_t bits) {
        uint32_t u = uint32_t(bits) << 16;
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }

    static const char *mode_name() { return "grouped"; }

    template <class T> T *scratch_ptr(size_t offset) const {
        return reinterpret_cast<T *>(static_cast<char *>(d_scratch_.ptr) + offset);
    }

    __half *kv_ptr(int layer, bool is_v) const {
        bool local = (layer % 4) != 3;
        size_t base = 0;
        if (local) {
            int local_idx = layer - (layer / 4);
            base = size_t(local_idx * 2 + (is_v ? 1 : 0)) * ws_.kv_local_per_layer_kv_bytes;
        } else {
            int global_idx = layer / 4;
            base = ws_.kv_local_bytes +
                   size_t(global_idx * 2 + (is_v ? 1 : 0)) * ws_.kv_global_per_layer_kv_bytes;
        }
        return reinterpret_cast<__half *>(static_cast<char *>(d_kv_.ptr) + base);
    }

    KvQ4Group *kv_global_q4_ptr(int layer, bool is_v) const {
        int global_idx = layer / 4;
        size_t base = ws_.kv_local_bytes +
                      size_t(global_idx * 2 + (is_v ? 1 : 0)) * ws_.kv_global_per_layer_kv_bytes;
        return reinterpret_cast<KvQ4Group *>(static_cast<char *>(d_kv_.ptr) + base);
    }

    void project(const uint32_t *codes, const Params *params, const uint32_t *a,
                 unsigned stride_a_words, const int32_t *sums, unsigned stride_sums,
                 const float *sx, unsigned m, unsigned n, unsigned k, float *out,
                 unsigned stride_out) {
        launch_projection<kProjectionRows>(stream_.handle, codes, params, a, stride_a_words, sums,
                                           stride_sums, sx, m, n, k, out, stride_out);
    }

    // Share the dispatch between prefill, graph replay and operator timing.
    template <typename KV>
    void attend(const float *q, const KV *k, const KV *v, const float *qkvg, float *out, float *pm,
                float *pl, float *po, int pos, int m, const int32_t *device_pos, int slots, bool local,
                int splits, bool fast_prefill = false, bool verify = false, int seg_keys = 0) {
        if (m > 1) {
            if (verify && adaptive_split_k_ && splits > 1) {
                if constexpr (std::is_same_v<KV, KvQ4Group>) {
                    if (seg_keys > 0) {
                        launch_fa2_inv(stream_.handle, q, k, v, pm, pl, po, pos, nullptr, m, slots,
                                       splits, seg_keys);
                        return;
                    }
                }
                launch_wave_attention_verify(stream_.handle, q, k, v, pm, pl, po, pos, m, slots,
                                             local, splits);
                return;
            }
            if (verify) {
                hipLaunchKernelGGL(ordered_attention<KV>, dim3(kNumQHeads, m, splits),
                                   kOrderedThreads<KV>, 0, stream_.handle, q, k, v,
                                   splits == 1 ? qkvg : nullptr, out, pm, pl, po,
                                   pos, nullptr, slots, local, splits);
                return;
            }
            launch_prefill_attention(stream_.handle, q, k, v, qkvg, out, pm, pl, po, pos, m, slots,
                                     local, splits, fast_prefill, qk_int8_);
            return;
        }
        if (adaptive_split_k_ && splits > 1) {
            if constexpr (std::is_same_v<KV, KvQ4Group>) {
                if (seg_keys > 0) {
                    launch_fa2_inv(stream_.handle, q, k, v, pm, pl, po, pos, device_pos, 1, slots,
                                   splits, seg_keys);
                    return;
                }
            }
            launch_wave_attention(stream_.handle, q, k, v, pm, pl, po, pos, device_pos, slots, local,
                                  splits);
            return;
        }
        hipLaunchKernelGGL(ordered_attention<KV>, dim3(kNumQHeads, 1, splits), kOrderedThreads<KV>,
                           0, stream_.handle, q, k, v, splits == 1 ? qkvg : nullptr, out, pm, pl, po,
                           pos, device_pos, slots, local, splits);
    }

    // The single-CU reduction wins for four splits. LoRA needs the
    // original gated FP32 vector, and longer contexts need more CUs.
    bool fuse_decode_attention(int splits) const {
        return splits == kFusedSplits && !lora_;
    }

    void reduce_decode_attention(int splits, const float *pm, const float *pl, const float *po,
                                 const float *qkvg, float *out) {
        auto kernel = splits >= 256 && splits % 64 == 0 ? attention_splitk_reduce_long
                                                       : attention_splitk_reduce;
        hipLaunchKernelGGL(kernel, kNumQHeads, kHeadDim, 0, stream_.handle,
                           pm, pl, po, qkvg, out, 1, splits);
    }

    void finish_decode_attention(int splits, const float *pm, const float *pl, const float *po,
                                 const float *qkvg, float *out, float *sx, int8_t *a8,
                                 int32_t *sums) {
        if (fuse_decode_attention(splits)) {
            hipLaunchKernelGGL(attention_reduce_a8, 1, kAttentionA8Threads, 0, stream_.handle,
                               pm, pl, po, qkvg, sx, a8, sums);
            return;
        }
        if (splits > 1)
            reduce_decode_attention(splits, pm, pl, po, qkvg, out);
        hipLaunchKernelGGL(attention_a8, 1, kAttentionA8Threads, 0, stream_.handle,
                           out, sx, a8, sums);
    }

    AttentionSplits splits_for(int pos, int m = 1) const {
        auto splits = attention_splits(pos, m, adaptive_split_k_, kv_mode_ == KvMode::GlobalQ4,
                                       inv_shift_);
        return inv_compact_ ? compact_inv_splits(pos, splits) : splits;
    }

    // Segment count (2^shift) of the Global Q4 decode and verify schedule. Decode and verify
    // must share it, so change it only between requests.
    void set_inv_shift(int shift) {
        if (shift < 7 || shift > kInvShiftMax)
            throw std::invalid_argument("inv shift must be in [7, 9]");
        inv_shift_ = shift;
    }

    void sync_rng(uint64_t seed) {
        uint64_t s = seed ? seed : 0x9e3779b97f4a7c15ULL;
        if (!rng_initialized_ || rng_seed_ != s) {
            rng_seed_ = s;
            rng_initialized_ = true;
            HIP(hipMemcpyAsync(scratch_ptr<uint64_t>(ws_.off_rng_state), &rng_seed_,
                               sizeof(uint64_t), hipMemcpyHostToDevice, stream_.handle));
        }
    }

public:
    void set_attention_inv_shift(int shift, bool compact = false) {
        if (compact && (!adaptive_split_k_ || kv_mode_ != KvMode::GlobalQ4))
            throw std::invalid_argument("--inv-compact requires --adaptive-split-k and Q4 KV");
        set_inv_shift(shift);
        inv_compact_ = compact;
    }
    // Opt-in: Global Q4 prefill scores with int8 Q and sdot4 (approximate, needs --adaptive-split-k).
    void set_qk_int8(bool on) { qk_int8_ = on; }
    void enable_gate_fusion() {
        if (!adaptive_split_k_)
            throw std::invalid_argument("--fuse-gate-up requires --adaptive-split-k");
        fuse_gate_up_ = true;
    }
    void set_sparse_audit(int pos) {
        if (!adaptive_split_k_ || kv_mode_ != KvMode::GlobalQ4 || sparse_ || qk_int8_ ||
            plan_.chunk != 512 || pos < kSparseMinPos || pos % 512 ||
            pos > std::min(plan_.capacity, 262144) - 512 ||
            ws_.split_states < size_t(512 * kNumQHeads * kSparseSplits))
            throw std::invalid_argument("--audit-sparse-pos needs dense adaptive Q4, chunk 512 "
                                        "and a full aligned chunk in [16384, 262144)");
        sparse_audit_pos_ = pos;
    }
    // Opt-in (P15-06): block-sparse Global prefill from 16K tokens on, keeping `topk` scored blocks
    // of 64 keys per KV head and chunk. Approximate. Decode and verify stay dense.
    void set_sparse_prefill(int topk, int rows = kSparseRowsPerGroup, bool adaptive = false,
                            unsigned dense_mask = 0) {
        if (!adaptive_split_k_ || kv_mode_ != KvMode::GlobalQ4)
            throw std::invalid_argument("--sparse-prefill requires --adaptive-split-k and Q4 KV");
        sparse_ = std::make_unique<SparseScratch>(topk, plan_.capacity, plan_.chunk, rows,
                                                   WorkspacePlan::kGlobalLayers, adaptive, dense_mask);
    }
    MuseEngine(const std::string &mi50_path, int capacity, int chunk,
               bool verify_tensor_sha = false, KvMode kv_mode = KvMode::GlobalQ4,
               bool adaptive_split_k = false, bool direct_io = false,
               size_t kv_cache_vram_bytes = 0)
        : plan_(capacity, chunk), kv_mode_(kv_mode), adaptive_split_k_(adaptive_split_k),
          prefix_(plan_) {
        auto t0 = std::chrono::steady_clock::now();
        size_t free_vram = require_mi50();
        void *host = nullptr, *mapped = nullptr;
        HIP(hipHostMalloc(&host, sizeof(int32_t), hipHostMallocMapped));
        host_token_.reset(static_cast<int32_t *>(host));
        HIP(hipHostGetDevicePointer(&mapped, host, 0));
        mapped_token_ = static_cast<int32_t *>(mapped);
        size_t dev_free = 0, dev_total = 0;
        HIP(hipMemGetInfo(&dev_free, &dev_total));
        total_vram_bytes_ = dev_total;

        Container cnt = Container::open(mi50_path);
        model_revision_ = cnt.revision();

        const std::string base = "model.language_model.";
        std::vector<WeightUpload> weight_items;
        weight_items.reserve(420);
        size_t w_cursor = 0;
        auto plan_weight = [&](const std::string &name, uint8_t dtype,
                               std::initializer_list<uint64_t> shape) -> size_t {
            const auto &e = cnt.require(name, dtype, shape);
            size_t off = align_up(w_cursor, 256);
            w_cursor = checked_add(off, static_cast<size_t>(e.nbytes));
            weight_items.push_back({&e, off});
            return off;
        };

        struct NormItem {
            const TensorEntry *entry;
            size_t fp32_offset;
        };
        std::vector<NormItem> norm_items;
        norm_items.reserve(209);
        size_t n_cursor = 0;
        auto plan_norm = [&](const std::string &name) -> size_t {
            const auto &e = cnt.require(name, DtypeBF16, {WorkspacePlan::kHidden});
            size_t off = align_up(n_cursor, 256);
            n_cursor = checked_add(off, WorkspacePlan::kHidden * sizeof(float));
            norm_items.push_back({&e, off});
            return off;
        };

        size_t off_emb_c = plan_weight(base + "embed_tokens.codes", DtypeU8, {vocab, 3328});
        size_t off_emb_m = plan_weight(base + "embed_tokens.meta", DtypeF16, {vocab, 26, 2});
        // Pad only the physical layout. Upload verification and all output
        // strides still use the original vocabulary.
        constexpr size_t head_code_bytes = WorkspacePlan::kHidden / 2;
        constexpr size_t head_meta_bytes = WorkspacePlan::kHidden / 256 * sizeof(Params);
        constexpr size_t pad_codes = (kPaddedVocab - vocab) * head_code_bytes;
        constexpr size_t pad_meta = (kPaddedVocab - vocab) * head_meta_bytes;
        size_t off_head_c = plan_weight("lm_head.codes", DtypeU8, {vocab, 3328});
        w_cursor = checked_add(w_cursor, pad_codes);
        size_t off_head_m = plan_weight("lm_head.meta", DtypeF16, {vocab, 26, 2});
        w_cursor = checked_add(w_cursor, pad_meta);
        size_t off_fnorm = plan_norm(base + "norm.weight");

        struct LayerOffsets {
            size_t qc, qm, oc, om, gc, gm, dc, dm, in, pa, pf, pfn;
        };
        std::array<LayerOffsets, WorkspacePlan::kLayers> lo{};
        for (size_t i = 0; i < WorkspacePlan::kLayers; ++i) {
            std::string p = base + "layers." + std::to_string(i) + ".";
            lo[i].qc = plan_weight(p + "self_attn.qkvg.codes", DtypeU8, {8704, 3328});
            lo[i].qm = plan_weight(p + "self_attn.qkvg.meta", DtypeF16, {8704, 26, 2});
            lo[i].oc = plan_weight(p + "self_attn.o_proj.codes", DtypeU8, {6656, 2048});
            lo[i].om = plan_weight(p + "self_attn.o_proj.meta", DtypeF16, {6656, 16, 2});
            lo[i].gc = plan_weight(p + "mlp.gate_up.codes", DtypeU8, {39936, 3328});
            lo[i].gm = plan_weight(p + "mlp.gate_up.meta", DtypeF16, {39936, 26, 2});
            lo[i].dc = plan_weight(p + "mlp.down_proj.codes", DtypeU8, {6656, 9984});
            lo[i].dm = plan_weight(p + "mlp.down_proj.meta", DtypeF16, {6656, 78, 2});
            lo[i].in = plan_norm(p + "input_layernorm.weight");
            lo[i].pa = plan_norm(p + "post_attention_layernorm.weight");
            lo[i].pf = plan_norm(p + "pre_feedforward_layernorm.weight");
            lo[i].pfn = plan_norm(p + "post_feedforward_layernorm.weight");
        }

        size_t total_w = checked_add(align_up(w_cursor, 256), align_up(n_cursor, 256));
        ws_ = WorkspacePlan::create(plan_, total_w, kv_mode_, 256ULL << 20, 1,
                                    kv_cache_vram_bytes);
        ws_.check_vram(free_vram);

        d_weights_.allocate(align_up(w_cursor, 256));
        d_norms_.allocate(align_up(n_cursor, 256));
        d_kv_.allocate(ws_.kv_total_bytes);
        if (ws_.kv_cache_vram_bytes > 0)
            d_vram_cache_.allocate(ws_.kv_cache_vram_bytes);
        d_scratch_.allocate(ws_.scratch_bytes);
        d_sample_vals_.allocate(16384 * sizeof(float));
        d_sample_ids_.allocate(16384 * sizeof(int32_t));
        hipLaunchKernelGGL(init_rope_freq, dim3(1), dim3(64), 0, stream_.handle,
                           scratch_ptr<double>(ws_.off_rope_freq));

        auto w_ptr = [&](size_t off) -> char * {
            return static_cast<char *>(d_weights_.ptr) + off;
        };
        auto n_ptr = [&](size_t off) -> float * {
            return reinterpret_cast<float *>(static_cast<char *>(d_norms_.ptr) + off);
        };

        embed_codes_ = reinterpret_cast<const uint32_t *>(w_ptr(off_emb_c));
        embed_meta_ = reinterpret_cast<const Params *>(w_ptr(off_emb_m));
        lm_head_codes_ = reinterpret_cast<const uint32_t *>(w_ptr(off_head_c));
        lm_head_meta_ = reinterpret_cast<const Params *>(w_ptr(off_head_m));
        final_norm_ = n_ptr(off_fnorm);

        for (size_t i = 0; i < WorkspacePlan::kLayers; ++i) {
            layers_[i].qkvg_codes = reinterpret_cast<const uint32_t *>(w_ptr(lo[i].qc));
            layers_[i].qkvg_meta = reinterpret_cast<const Params *>(w_ptr(lo[i].qm));
            layers_[i].o_codes = reinterpret_cast<const uint32_t *>(w_ptr(lo[i].oc));
            layers_[i].o_meta = reinterpret_cast<const Params *>(w_ptr(lo[i].om));
            layers_[i].gate_up_codes = reinterpret_cast<const uint32_t *>(w_ptr(lo[i].gc));
            layers_[i].gate_up_meta = reinterpret_cast<const Params *>(w_ptr(lo[i].gm));
            layers_[i].down_codes = reinterpret_cast<const uint32_t *>(w_ptr(lo[i].dc));
            layers_[i].down_meta = reinterpret_cast<const Params *>(w_ptr(lo[i].dm));
            layers_[i].in_norm = n_ptr(lo[i].in);
            layers_[i].post_attn_norm = n_ptr(lo[i].pa);
            layers_[i].pre_ffn_norm = n_ptr(lo[i].pf);
            layers_[i].post_ffn_norm = n_ptr(lo[i].pfn);
        }

        upload_weights(cnt, weight_items, d_weights_.ptr, stream_.handle, verify_tensor_sha,
                       &startup_timing_, direct_io);

        // Read and expand BF16 norms to FP32, then upload.
        auto t_norms = std::chrono::steady_clock::now();
        std::vector<uint16_t> bf16_buf(WorkspacePlan::kHidden);
        std::vector<float> fp32_norms(align_up(n_cursor, 256) / sizeof(float), 0.0f);
        for (const auto &ni : norm_items) {
            cnt.read_tensor(*ni.entry, bf16_buf.data(), verify_tensor_sha);
            float *dst = fp32_norms.data() + (ni.fp32_offset / sizeof(float));
            for (size_t j = 0; j < WorkspacePlan::kHidden; ++j)
                dst[j] = bf16_to_f32(bf16_buf[j]);
        }
        HIP(hipMemcpyAsync(d_norms_.ptr, fp32_norms.data(), align_up(n_cursor, 256),
                           hipMemcpyHostToDevice, stream_.handle));
        HIP(hipStreamSynchronize(stream_.handle));
        startup_timing_.norms_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_norms)
                .count();

        {
            auto t_repack = std::chrono::steady_clock::now();
            Buffer temp;
            temp.allocate(kRepackBytes);
            HIP(hipMemsetAsync(w_ptr(off_head_c + vocab * head_code_bytes), 0, pad_codes, stream_.handle));
            HIP(hipMemsetAsync(w_ptr(off_head_m + vocab * head_meta_bytes), 0, pad_meta,
                               stream_.handle));
            repack_projection(stream_.handle, w_ptr(off_head_c), w_ptr(off_head_m), kPaddedVocab,
                              WorkspacePlan::kHidden, temp.ptr);
            for (const auto &layer : lo) {
                auto pack = [&](size_t codes, size_t meta, unsigned n, unsigned k) {
                    repack_projection(stream_.handle, w_ptr(codes), w_ptr(meta), n, k, temp.ptr);
                };
                pack(layer.qc, layer.qm, 8704, 6656);
                pack(layer.oc, layer.om, 6656, 4096);
                pack(layer.gc, layer.gm, 39936, 6656);
                pack(layer.dc, layer.dm, 6656, 19968);
            }
            HIP(hipStreamSynchronize(stream_.handle));
            startup_timing_.repack_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                          t_repack)
                    .count();
        }

        HIP(hipMemGetInfo(&dev_free, &dev_total));
        peak_vram_bytes_ = dev_total - dev_free;
        auto t1 = std::chrono::steady_clock::now();
        cold_start_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
        startup_timing_.total_ms = cold_start_ms_;
    }

    const Plan &plan() const { return plan_; }
    KvMode kv_mode() const { return kv_mode_; }
    double cold_start_ms() const { return cold_start_ms_; }
    const StartupTiming &startup_timing() const { return startup_timing_; }
    size_t peak_vram_bytes() const { return peak_vram_bytes_; }
    size_t total_vram_bytes() const { return total_vram_bytes_; }
    const WorkspacePlan &workspace() const { return ws_; }
    const std::string &revision() const { return model_revision_; }
    bool hip_graph_enabled() const { return hip_graph_enabled_; }
    bool hip_graph_failed() const { return hip_graph_failed_; }
    int graph_captures() const { return graph_captures_; }
    int graph_replays() const { return graph_replays_; }
    const uint32_t *embed_codes() const { return embed_codes_; }
    const Params *embed_meta() const { return embed_meta_; }
    const uint32_t *lm_head_codes() const { return lm_head_codes_; }
    const Params *lm_head_meta() const { return lm_head_meta_; }
    hipStream_t stream_handle() const { return stream_.handle; }
    int prefix_position() const { return prefix_.position(); }

    void set_hip_graph(bool enabled) {
        if (hip_graph_enabled_ != enabled) {
            hip_graph_enabled_ = enabled;
            invalidate_graph();
        }
    }

    void set_lora(const LoraAdapter *adapter, float strength = 1.0f) {
        const LoraAdapter *next_lora = nullptr;
        float next_strength = 0.0f;
        float next_scale = 0.0f;
        if (adapter != nullptr) {
            next_scale = lora_effective_scale(adapter->alpha(), adapter->rank(), strength);
            if (next_scale != 0.0f) {
                next_lora = adapter;
                next_strength = strength;
                if (!d_lora_low_.ptr) {
                    size_t elems = std::max<size_t>(size_t(plan_.chunk) * 8u,
                                                    DFlashDrafter::kMaxBlock * 64u * 8u);
                    d_lora_low_.allocate(elems * sizeof(float));
                }
            }
        }
        if (lora_ != next_lora || lora_scale_ != next_scale)
            invalidate_graph();
        lora_ = next_lora;
        lora_strength_ = next_strength;
        lora_scale_ = next_scale;
    }

    void launch_lora_proj(const float *x, const float *a, const float *b_t, float *out,
                          unsigned m, unsigned n, unsigned k, bool verify = false) {
        float *d_low = d_lora_low_.as<float>();
        // Verify each proposal with the same FP32 reduction order as M=1 decode.
        if ((m <= 4u || (verify && m <= DFlashDrafter::kMaxBlock)) &&
            (k % 256u) == 0u && (n % 2u) == 0u) {
            unsigned chunks64 = k / 256u;
            unsigned splits = (k == 4096u) ? 16u : ((k == 19968u) ? 39u : std::min(chunks64, 32u));
            unsigned rank = unsigned(lora_->rank());
            hipLaunchKernelGGL(lora_a_proj_splitk_kernel, dim3(splits, rank, m), dim3(64), 0,
                               stream_.handle, x, a, d_low, m, k, rank, splits);
            hipLaunchKernelGGL(lora_b_add_splitk_kernel, dim3(((n >> 1) + 63u) / 64u, m), dim3(64),
                               0, stream_.handle, d_low, b_t, out, m, n, lora_->rank(), splits,
                               lora_scale_);
            return;
        }
        hipLaunchKernelGGL(HIP_KERNEL_NAME(lora_a_proj_kernel<8>), dim3(m), dim3(256), 0,
                           stream_.handle, x, a, d_low, m, k, lora_->rank());
        hipLaunchKernelGGL(lora_b_add_kernel, dim3((n + 255u) / 256u, m), dim3(256), 0,
                           stream_.handle, d_low, b_t, out, m, n, lora_->rank(), lora_scale_);
    }

    const LoraAdapter *lora() const { return lora_; }
    float lora_scale() const { return lora_scale_; }

    MuseEngine(const MuseEngine &) = delete;
    MuseEngine &operator=(const MuseEngine &) = delete;
    ~MuseEngine() { invalidate_graph(); }

    void reset() {
        if (sparse_)
            sparse_->truncate(0);
        prefix_.reset();
        rng_initialized_ = false;
        invalidate_graph();
    }

    PrefixKey prefix_key() const {
        const char *layout =
            (kv_mode_ == KvMode::GlobalQ4) ? "swa-fp16-global-q4" : "swa-fp16-global-fp16";
        std::optional<AdapterKey> ak;
        if (lora_ != nullptr) {
            ak = AdapterKey{lora_->revision(), lora_->sha256(), "hip-fp32-v1", lora_scale_};
        }
        // Approximate prefill modes write different KV, so they get their own identity: int8 QK,
        // and sparse prefill with its exact top-k and fixed schedule constants.
        std::string arithmetic = std::string(mode_name()) + (adaptive_split_k_ ? "-adaptive" : "-fixed") +
                                 std::to_string(plan_.chunk);
        if (adaptive_split_k_ && kv_mode_ == KvMode::GlobalQ4)
            arithmetic += "-inv" + std::to_string(inv_shift_);
        if (inv_compact_)
            arithmetic += "-compact64";
        if (qk_int8_)
            arithmetic += "-qk8";
        if (sparse_)
            arithmetic += "-sparse" + std::to_string(sparse_->topk) + ".q" +
                          std::to_string(sparse_->rows) + ".r" +
                          std::to_string(kSparseRecent) + ".s" + std::to_string(kSparseSplits) + ".m" +
                          std::to_string(kSparseMinPos);
        if (sparse_ && sparse_->adaptive)
            arithmetic += ".adaptive128-192-256v1";
        if (sparse_ && sparse_->dense_mask)
            arithmetic += ".dense" + std::to_string(sparse_->dense_mask);
        return PrefixKey{model_revision_, "a40eef9-tok", layout, std::move(arithmetic), ak};
    }

    // Run 52 blocks starting at absolute `pos` for `ids.size() <= plan.chunk` tokens.
    // Returns true because valid logits for the last token (or all tokens if `all_logits`) are
    // left in `scratch[off_logits]`.
    bool forward_chunk(int pos, std::span<const int> ids, bool all_logits = false,
                       TraceData *trace = nullptr, uint16_t *d_taps_out = nullptr,
                       int32_t *d_verify_preds_out = nullptr, bool ids_on_device = false,
                       int device_m = 0) {
        int32_t *d_ids = scratch_ptr<int32_t>(ws_.off_ids);
        int m = 0;
        if (ids_on_device) {
            m = device_m;
            if (pos < 0 || m <= 0 || m > plan_.chunk || pos + m > plan_.capacity)
                throw std::invalid_argument("invalid device-side chunk position or size");
        } else {
            plan_.validate(pos, ids);
            m = static_cast<int>(ids.size());
            if (m > plan_.chunk)
                throw std::invalid_argument("chunk size exceeds plan.chunk");
            std::vector<int32_t> h_ids(ids.begin(), ids.end());
            HIP(hipMemcpyAsync(d_ids, h_ids.data(), size_t(m) * sizeof(int32_t),
                               hipMemcpyHostToDevice, stream_.handle));
        }

        float *d_x = scratch_ptr<float>(ws_.off_x);
        float *d_norm = scratch_ptr<float>(ws_.off_norm_out);
        int8_t *d_a8 = scratch_ptr<int8_t>(ws_.off_a8_codes);
        int32_t *d_sums = scratch_ptr<int32_t>(ws_.off_a8_sums);
        float *d_sx = scratch_ptr<float>(ws_.off_a8_sx);

        float *d_qkvg = scratch_ptr<float>(ws_.off_qkvg);
        float *d_q = scratch_ptr<float>(ws_.off_q);
        float *d_attn_out = scratch_ptr<float>(ws_.off_attn_out);
        float *d_pm = scratch_ptr<float>(ws_.off_splitk_m);
        float *d_pl = scratch_ptr<float>(ws_.off_splitk_l);
        float *d_po = scratch_ptr<float>(ws_.off_splitk_o);
        float *d_o_out = scratch_ptr<float>(ws_.off_o_out);

        float *d_gate_up = scratch_ptr<float>(ws_.off_gate_up);
        float *d_swiglu = scratch_ptr<float>(ws_.off_swiglu);
        float *d_swiglu_peaks = scratch_ptr<float>(ws_.off_swiglu_peaks);
        float *d_down = scratch_ptr<float>(ws_.off_down);
        float *d_logits = scratch_ptr<float>(ws_.off_logits);
        const double *d_rope_freq = scratch_ptr<double>(ws_.off_rope_freq);

        // 1. Embedding lookup (+ optional embed LoRA) + unweighted RMSNorm (eps=1e-5)
        if (lora_ != nullptr && lora_->has_embed()) {
            hipLaunchKernelGGL(embed_lookup_lora_norm, dim3(m), dim3(256), 0, stream_.handle,
                               embed_codes_, embed_meta_, d_ids, lora_->embed_a(),
                               lora_->embed_b_t(), lora_->rank(), lora_scale_, m,
                               int(WorkspacePlan::kHidden), d_x);
        } else {
            hipLaunchKernelGGL(embed_lookup_norm, dim3(m), dim3(256), 0, stream_.handle,
                               embed_codes_, embed_meta_, d_ids, m, int(WorkspacePlan::kHidden),
                               d_x);
        }

        auto should_trace = [&](int layer) {
            if (!trace)
                return false;
            return std::find(trace->layers_to_trace.begin(), trace->layers_to_trace.end(),
                             layer) != trace->layers_to_trace.end();
        };

        auto copy_vec = [&](const float *dev, size_t count) {
            std::vector<float> host(count);
            HIP(hipMemcpyAsync(host.data(), dev, count * sizeof(float), hipMemcpyDeviceToHost,
                               stream_.handle));
            HIP(hipStreamSynchronize(stream_.handle));
            return host;
        };

        const auto partition = splits_for(pos, m);
        const bool verify = all_logits && d_verify_preds_out != nullptr;
        bool use_fused = (trace == nullptr);
        if (use_fused) {
            hipLaunchKernelGGL(batched_rmsnorm_a8, dim3(m), dim3(256), 0, stream_.handle, d_x,
                               layers_[0].in_norm, m, int(WorkspacePlan::kHidden), 1e-5f, true,
                               d_norm, d_sx, d_a8, d_sums);
        }

        if (sparse_)
            sparse_->truncate(pos);

        // 2. 52 transformer blocks
        for (int i = 0; i < int(WorkspacePlan::kLayers); ++i) {
            const auto &lw = layers_[size_t(i)];
            bool local = (i % 4) != 3;
            int slots = local ? plan_.ring : plan_.capacity;
            __half *k_cache = kv_ptr(i, false);
            __half *v_cache = kv_ptr(i, true);

            // Input norm + A8 (centered, eps=1e-5); skipped for i > 0 when fused from previous layer.
            if (!use_fused) {
                hipLaunchKernelGGL(batched_rmsnorm_a8, dim3(m), dim3(256), 0, stream_.handle, d_x,
                                   lw.in_norm, m, int(WorkspacePlan::kHidden), 1e-5f, true,
                                   d_norm, d_sx, d_a8, d_sums);
            }

            // QKVG projection
            project(lw.qkvg_codes, lw.qkvg_meta, reinterpret_cast<const uint32_t *>(d_a8),
                    WorkspacePlan::kHidden / 4, d_sums, WorkspacePlan::kHidden / 256, d_sx,
                    unsigned(m), 8704, WorkspacePlan::kHidden, d_qkvg, 8704);

            // QK norm + scale 3.87 + half-split RoPE (local) + FP16 or Global-Q4 KV cache write
            // DFlash verification must reproduce the partition used by standalone
            // decode for each query. A draft can straddle a graph threshold.
            auto attend_chunk = [&](auto *keys, auto *values) {
                if constexpr (std::is_same_v<std::remove_cv_t<std::remove_pointer_t<decltype(keys)>>,
                                             KvQ4Group>) {
                    if (sparse_ && !local && !verify && sparse_->enabled(pos, m, i / 4)) {
                        sparse_->select(stream_.handle, keys, d_q, pos, m, i / 4);
                        sparse_->attend(stream_.handle, keys, values, d_q, d_qkvg, d_attn_out, d_pm,
                                        d_pl, d_po, pos, plan_.capacity, m, qk_int8_);
                        hipLaunchKernelGGL(attention_splitk_reduce, dim3(kNumQHeads, m), kHeadDim, 0,
                                           stream_.handle, d_pm, d_pl, d_po, d_qkvg, d_attn_out, m,
                                           kSparseSplits);
                        return;
                    }
                }
                for (int first = 0; first < m;) {
                    auto schedule = verify ? splits_for(pos + first) : partition;
                    int splits = local ? schedule.local : schedule.global;
                    int seg_keys = local ? 0 : schedule.global_seg;
                    int count = m - first;
                    if (verify) {
                        if (count > 16)
                            count = 16;
                        while (count > 1 && splits_for(pos + first + count - 1) != schedule)
                            --count;
                    }
                    auto *gate = d_qkvg + first * kQkvgCols;
                    auto *out = d_attn_out + first * kNumQHeads * kHeadDim;
                    // FA2 changes the reduction order and can flip greedy argmax.
                    // All draft sources must use the same partitions as M=1.
                    attend(d_q + first * kNumQHeads * kHeadDim, keys, values, gate, out,
                           d_pm, d_pl, d_po, pos + first, count, nullptr, slots, local, splits,
                           adaptive_split_k_ && !verify, verify, seg_keys);
                    if (splits > 1) {
                        hipLaunchKernelGGL(attention_splitk_reduce, dim3(kNumQHeads, count), kHeadDim,
                                           0, stream_.handle, d_pm, d_pl, d_po, gate, out, count,
                                           splits);
                    }
                    first += count;
                }
            };
            bool global_q4 = (!local && kv_mode_ == KvMode::GlobalQ4);
            if (global_q4) {
                KvQ4Group *k_q4 = kv_global_q4_ptr(i, false);
                KvQ4Group *v_q4 = kv_global_q4_ptr(i, true);
                hipLaunchKernelGGL(qkv_norm_kv_write_global_q4, dim3(36, m), dim3(64), 0,
                                   stream_.handle, d_qkvg, d_q, k_q4, v_q4, pos, m);
                attend_chunk(k_q4, v_q4);
                if (pos == sparse_audit_pos_ && !verify && m == 512)
                    audit_sparse_layer(stream_.handle, i, pos, m, plan_.capacity, k_q4, v_q4,
                                       d_q, d_qkvg, d_attn_out, d_pm, d_pl, d_po, copy_vec);
            } else {
                hipLaunchKernelGGL(qkv_norm_rope_kv_write, dim3(36, m), dim3(64), 0, stream_.handle,
                                   d_qkvg, d_q, k_cache, v_cache, pos, m, slots, local,
                                   d_rope_freq);
                attend_chunk(k_cache, v_cache);
            }

            bool do_trace = should_trace(i);
            if (do_trace) {
                std::string prefix = "blk." + std::to_string(i) + ".";
                trace->tensors[prefix + "q"] = copy_vec(d_q, size_t(m) * 32 * 128);
                std::vector<float> k_f32(size_t(m) * 2 * 128), v_f32(size_t(m) * 2 * 128);
                HIP(hipStreamSynchronize(stream_.handle));
                if (global_q4) {
                    const KvQ4Group *k_q4 = kv_global_q4_ptr(i, false);
                    const KvQ4Group *v_q4 = kv_global_q4_ptr(i, true);
                    std::vector<KvQ4Group> q4_tmp(kNumKVHeads * kKvQ4GroupsPerHead);
                    for (int tok = 0; tok < m; ++tok) {
                        int slot = pos + tok;
                        size_t g_off = size_t(slot) * kNumKVHeads * kKvQ4GroupsPerHead;
                        HIP(hipMemcpy(q4_tmp.data(), k_q4 + g_off,
                                      q4_tmp.size() * sizeof(KvQ4Group), hipMemcpyDeviceToHost));
                        for (int h = 0; h < kNumKVHeads; ++h)
                            for (int g = 0; g < kKvQ4GroupsPerHead; ++g)
                                kv_q4_dequantize_group(
                                    q4_tmp[h * kKvQ4GroupsPerHead + g],
                                    &k_f32[(size_t(tok) * kNumKVHeads + h) * kHeadDim + g * 32]);
                        HIP(hipMemcpy(q4_tmp.data(), v_q4 + g_off,
                                      q4_tmp.size() * sizeof(KvQ4Group), hipMemcpyDeviceToHost));
                        for (int h = 0; h < kNumKVHeads; ++h)
                            for (int g = 0; g < kKvQ4GroupsPerHead; ++g)
                                kv_q4_dequantize_group(
                                    q4_tmp[h * kKvQ4GroupsPerHead + g],
                                    &v_f32[(size_t(tok) * kNumKVHeads + h) * kHeadDim + g * 32]);
                    }
                } else {
                    std::vector<__half> kv_tmp(2 * 128);
                    for (int tok = 0; tok < m; ++tok) {
                        int slot = local ? ((pos + tok) % slots) : (pos + tok);
                        HIP(hipMemcpy(kv_tmp.data(), k_cache + size_t(slot) * 2 * 128,
                                      kv_tmp.size() * sizeof(__half), hipMemcpyDeviceToHost));
                        for (size_t d = 0; d < 256; ++d)
                            k_f32[size_t(tok) * 256 + d] = __half2float(kv_tmp[d]);
                        HIP(hipMemcpy(kv_tmp.data(), v_cache + size_t(slot) * 2 * 128,
                                      kv_tmp.size() * sizeof(__half), hipMemcpyDeviceToHost));
                        for (size_t d = 0; d < 256; ++d)
                            v_f32[size_t(tok) * 256 + d] = __half2float(kv_tmp[d]);
                    }
                }
                trace->tensors[prefix + "k"] = std::move(k_f32);
                trace->tensors[prefix + "v"] = std::move(v_f32);
                trace->tensors[prefix + "gated"] = copy_vec(d_attn_out, size_t(m) * 4096);
            }

            // A8(gated) -> o_proj -> post_attention_layernorm (centered, eps=1e-8) + residual -> d_x
            hipLaunchKernelGGL(attention_a8, dim3(m), dim3(kAttentionA8Threads), 0, stream_.handle,
                               d_attn_out, d_sx, d_a8, d_sums);
            project(lw.o_codes, lw.o_meta, reinterpret_cast<const uint32_t *>(d_a8), 4096 / 4,
                    d_sums, 4096 / 256, d_sx, unsigned(m), WorkspacePlan::kHidden, 4096, d_o_out,
                    WorkspacePlan::kHidden);
            if (lora_ != nullptr) {
                launch_lora_proj(d_attn_out, lora_->o_a(i), lora_->o_b_t(i), d_o_out, unsigned(m),
                                 unsigned(WorkspacePlan::kHidden), 4096u, verify);
            }
            if (use_fused) {
                hipLaunchKernelGGL(batched_post_norm_res_pre_norm_a8, dim3(m), dim3(kNormThreads), 0,
                                   stream_.handle, d_o_out, lw.post_attn_norm, d_x, lw.pre_ffn_norm, m,
                                   1e-8f, 1e-5f, true, d_sx, d_a8, d_sums);
            } else {
                hipLaunchKernelGGL(batched_post_norm_residual, dim3(m), dim3(256), 0,
                                   stream_.handle, d_o_out, lw.post_attn_norm, d_x, m,
                                   int(WorkspacePlan::kHidden), 1e-8f, true);
                if (do_trace)
                    trace->tensors["blk." + std::to_string(i) + ".residual"] =
                        copy_vec(d_x, size_t(m) * WorkspacePlan::kHidden);

                // Pre-FFN norm (centered, eps=1e-5) + A8
                hipLaunchKernelGGL(batched_rmsnorm_a8, dim3(m), dim3(256), 0, stream_.handle, d_x,
                                   lw.pre_ffn_norm, m, int(WorkspacePlan::kHidden), 1e-5f, true,
                                   d_norm, d_sx, d_a8, d_sums);
            }

            if (fuse_gate_up_ && m % 64 == 0 && !verify && !lora_) {
                launch_gate_swiglu(stream_.handle, lw.gate_up_codes, lw.gate_up_meta,
                                   reinterpret_cast<const uint32_t *>(d_a8), d_sums, d_sx, m, d_swiglu);
                hipLaunchKernelGGL(batched_swiglu_a8<true>, dim3(m), 256, 0, stream_.handle,
                                   nullptr, m, int(WorkspacePlan::kFfnHidden), d_swiglu, d_sx,
                                   d_a8, d_sums);
            } else {
                project(lw.gate_up_codes, lw.gate_up_meta, reinterpret_cast<const uint32_t *>(d_a8),
                        WorkspacePlan::kHidden / 4, d_sums, WorkspacePlan::kHidden / 256, d_sx,
                        unsigned(m), WorkspacePlan::kGateUpCols, WorkspacePlan::kHidden, d_gate_up,
                        WorkspacePlan::kGateUpCols);
                if (use_fused && m <= 16) {
                    launch_swiglu_a8(stream_.handle, d_gate_up, m, WorkspacePlan::kFfnHidden,
                                      d_swiglu, d_swiglu_peaks, d_sx, d_a8, d_sums);
                } else {
                    hipLaunchKernelGGL(batched_swiglu_a8<false>, dim3(m), dim3(256), 0, stream_.handle,
                                       d_gate_up, m, int(WorkspacePlan::kFfnHidden), d_swiglu, d_sx,
                                       d_a8, d_sums);
                }
            }
            project(lw.down_codes, lw.down_meta, reinterpret_cast<const uint32_t *>(d_a8),
                    WorkspacePlan::kFfnHidden / 4, d_sums, WorkspacePlan::kFfnHidden / 256, d_sx,
                    unsigned(m), WorkspacePlan::kHidden, WorkspacePlan::kFfnHidden, d_down,
                    WorkspacePlan::kHidden);
            if (lora_ != nullptr) {
                launch_lora_proj(d_swiglu, lora_->down_a(i), lora_->down_b_t(i), d_down,
                                 unsigned(m), unsigned(WorkspacePlan::kHidden),
                                 unsigned(WorkspacePlan::kFfnHidden), verify);
            }
            if (do_trace) {
                std::string prefix = "blk." + std::to_string(i) + ".";
                trace->tensors[prefix + "swiglu"] =
                    copy_vec(d_swiglu, size_t(m) * WorkspacePlan::kFfnHidden);
                trace->tensors[prefix + "ffn"] =
                    copy_vec(d_down, size_t(m) * WorkspacePlan::kHidden);
            }

            if (use_fused && (i + 1 < int(WorkspacePlan::kLayers))) {
                hipLaunchKernelGGL(batched_post_norm_res_pre_norm_a8, dim3(m), dim3(kNormThreads), 0,
                                   stream_.handle, d_down, lw.post_ffn_norm, d_x,
                                   layers_[size_t(i + 1)].in_norm, m, 1e-8f, 1e-5f, true, d_sx, d_a8,
                                   d_sums);
            } else if (use_fused && (m == 1 || all_logits)) {
                hipLaunchKernelGGL(batched_post_norm_res_pre_norm_a8, dim3(m), dim3(kNormThreads), 0,
                                   stream_.handle, d_down, lw.post_ffn_norm, d_x, final_norm_, m, 1e-8f,
                                   1e-5f, false, d_sx, d_a8, d_sums);
            } else {
                hipLaunchKernelGGL(batched_post_norm_residual, dim3(m), dim3(256), 0,
                                   stream_.handle, d_down, lw.post_ffn_norm, d_x, m,
                                   int(WorkspacePlan::kHidden), 1e-8f, true);
                if (do_trace)
                    trace->tensors["blk." + std::to_string(i) + ".x"] =
                        copy_vec(d_x, size_t(m) * WorkspacePlan::kHidden);
            }
            if (d_taps_out != nullptr &&
                (i == 0 || i == 12 || i == 24 || i == 36 || i == 48)) {
                unsigned tap_idx = unsigned(i / 12);
                hipLaunchKernelGGL(dflash_capture_tap_bf16_kernel,
                                   dim3(unsigned(WorkspacePlan::kHidden / 256), unsigned(m)),
                                   dim3(256), 0, stream_.handle, d_x, unsigned(m),
                                   unsigned(WorkspacePlan::kHidden), tap_idx,
                                   unsigned(DFlashDrafter::kNumTaps), d_taps_out);
            }
        }

        // 3. Final norm (uncentered, eps=1e-5) + LM head + output multiplier/softcap
        int lm_m = all_logits ? m : 1;
        const float *lm_x = all_logits ? d_x : (d_x + size_t(m - 1) * WorkspacePlan::kHidden);
        if (!use_fused || (!all_logits && m > 1)) {
            hipLaunchKernelGGL(batched_rmsnorm_a8, dim3(lm_m), dim3(256), 0, stream_.handle, lm_x,
                               final_norm_, lm_m, int(WorkspacePlan::kHidden), 1e-5f, false, d_norm,
                               d_sx, d_a8, d_sums);
        }
        if (trace) {
            trace->m = m;
            trace->final_norm = copy_vec(d_norm, size_t(lm_m) * WorkspacePlan::kHidden);
        }
        if (d_verify_preds_out != nullptr && trace == nullptr && all_logits &&
            m <= DFlashDrafter::kMaxBlock) {
            unsigned nblocks = launch_lm_head_verify_argmax_stage1(
                stream_.handle, lm_head_codes_, lm_head_meta_,
                reinterpret_cast<const uint32_t *>(d_a8), WorkspacePlan::kHidden / 4, d_sums,
                WorkspacePlan::kHidden / 256, d_sx, unsigned(m), vocab,
                WorkspacePlan::kHidden / 256, d_dflash_batch_vals_.as<float>(),
                d_dflash_batch_ids_.as<int32_t>());
            hipLaunchKernelGGL(dflash_batch_argmax_stage2_kernel, dim3(1, unsigned(m)), dim3(256),
                               0, stream_.handle, d_dflash_batch_vals_.as<float>(),
                               d_dflash_batch_ids_.as<int32_t>(), nblocks, d_verify_preds_out);
            return false;
        }
        launch_projection<kProjectionRows>(stream_.handle, lm_head_codes_, lm_head_meta_,
                          reinterpret_cast<const uint32_t *>(d_a8), WorkspacePlan::kHidden / 4, d_sums,
                          WorkspacePlan::kHidden / 256, d_sx, unsigned(lm_m), vocab,
                          WorkspacePlan::kHidden, d_logits, vocab);
        size_t logit_count = size_t(lm_m) * vocab;
        hipLaunchKernelGGL(apply_softcap, dim3((logit_count + 255) / 256), dim3(256), 0,
                           stream_.handle, d_logits, logit_count);
        if (trace)
            trace->logits = copy_vec(d_logits, logit_count);

        return true;
    }

    // Run a prompt from pos=0 in slices of `chunk_size` (<= plan.chunk) and return the final
    // token's logits (or all tokens if all_logits). Used for chunk-equivalence testing.
    std::vector<float> forward_prompt_chunked(std::span<const int> prompt, int chunk_size) {
        if (chunk_size < 1 || chunk_size > plan_.chunk)
            throw std::invalid_argument("invalid chunk_size");
        reset();
        plan_.validate(0, prompt);
        for (size_t off = 0; off < prompt.size(); off += size_t(chunk_size)) {
            auto sub = prompt.subspan(off, std::min(size_t(chunk_size), prompt.size() - off));
            forward_chunk(int(off), sub, false, nullptr);
        }
        std::vector<float> logits(vocab);
        HIP(hipMemcpyAsync(logits.data(), scratch_ptr<float>(ws_.off_logits),
                           size_t(vocab) * sizeof(float), hipMemcpyDeviceToHost, stream_.handle));
        HIP(hipStreamSynchronize(stream_.handle));
        return logits;
    }

    // Prefill ids[0..prefix_len) and dump M=1 decode logits for each position
    // in [prefix_len, ids.size()) to a raw FP32 binary file. Returns per-step argmax IDs.
    std::vector<int> dump_decode_logits(std::span<const int> ids, int prefix_len,
                                        const std::string &out_bin_path) {
        if (prefix_len < 1 || size_t(prefix_len) >= ids.size())
            throw std::invalid_argument("prefix_len must satisfy 1 <= prefix_len < ids.size()");
        reset();
        plan_.validate(0, ids);
        for (size_t off = 0; off < size_t(prefix_len); off += size_t(plan_.chunk)) {
            size_t len = std::min(size_t(plan_.chunk), size_t(prefix_len) - off);
            forward_chunk(int(off), ids.subspan(off, len), false, nullptr);
        }
        std::ofstream out(out_bin_path, std::ios::binary | std::ios::trunc);
        if (!out)
            throw std::runtime_error("cannot open logits output: " + out_bin_path);
        std::vector<float> host_logits(vocab);
        std::vector<int> top1_ids;
        top1_ids.reserve(ids.size() - size_t(prefix_len));
        for (size_t pos = size_t(prefix_len); pos < ids.size(); ++pos) {
            forward_chunk(int(pos), ids.subspan(pos, 1), false, nullptr);
            HIP(hipMemcpyAsync(host_logits.data(), scratch_ptr<float>(ws_.off_logits),
                               size_t(vocab) * sizeof(float), hipMemcpyDeviceToHost,
                               stream_.handle));
            HIP(hipStreamSynchronize(stream_.handle));
            out.write(reinterpret_cast<const char *>(host_logits.data()),
                      static_cast<std::streamsize>(size_t(vocab) * sizeof(float)));
            if (!out)
                throw std::runtime_error("failed writing logits output: " + out_bin_path);
            int best = int(std::max_element(host_logits.begin(), host_logits.end()) -
                           host_logits.begin());
            top1_ids.push_back(best);
        }
        return top1_ids;
    }

    // Sample 1 token from the last computed logits in `d_logits`. Only 4 bytes D2H in greedy and
    // GPU top-k (k <= 64) modes!
    int sample_token(const SamplerConfig &cfg, int logit_row_idx = 0) {
        const float *d_logits = scratch_ptr<float>(ws_.off_logits) + size_t(logit_row_idx) * vocab;
        int32_t *d_out_id = scratch_ptr<int32_t>(ws_.off_out_id);

        if (cfg.temperature <= 0.0f || cfg.top_k == 1) {
            int num_blocks = (vocab + 255) / 256;
            hipLaunchKernelGGL(logits_argmax_stage1, dim3(num_blocks), dim3(256), 0, stream_.handle,
                               d_logits, vocab, d_sample_vals_.as<float>(),
                               d_sample_ids_.as<int32_t>());
            hipLaunchKernelGGL(greedy_stage2, dim3(1), dim3(256), 0, stream_.handle,
                               d_sample_vals_.as<float>(), d_sample_ids_.as<int32_t>(), num_blocks,
                               d_out_id, nullptr);
            int32_t tok = -1;
            HIP(hipMemcpyAsync(&tok, d_out_id, sizeof(int32_t), hipMemcpyDeviceToHost,
                               stream_.handle));
            HIP(hipStreamSynchronize(stream_.handle));
            return tok;
        }

        if (cfg.top_k > 1 && cfg.top_k <= 64) {
            sync_rng(cfg.seed);
            constexpr int kStage1Blocks = 64;
            hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_stage1<64>), dim3(kStage1Blocks), dim3(256), 0,
                               stream_.handle, d_logits, vocab, cfg.top_k,
                               d_sample_vals_.as<float>(), d_sample_ids_.as<int32_t>());
            hipLaunchKernelGGL(topk_topp_sample_stage2, dim3(1), dim3(256), 0, stream_.handle,
                               d_sample_vals_.as<float>(), d_sample_ids_.as<int32_t>(),
                               kStage1Blocks * cfg.top_k, cfg.top_k, cfg.temperature, cfg.top_p,
                               scratch_ptr<uint64_t>(ws_.off_rng_state), d_out_id);
            int32_t tok = -1;
            HIP(hipMemcpyAsync(&tok, d_out_id, sizeof(int32_t), hipMemcpyDeviceToHost,
                               stream_.handle));
            HIP(hipStreamSynchronize(stream_.handle));
            return tok;
        }

        // Full-distribution fallback (top_k == 0 or top_k > 64)
        // The device holds the advancing state across sampler changes and snapshots.
        sync_rng(cfg.seed);
        uint64_t state;
        HIP(hipMemcpyAsync(&state, scratch_ptr<uint64_t>(ws_.off_rng_state), sizeof(state),
                           hipMemcpyDeviceToHost, stream_.handle));
        std::vector<float> logits(vocab);
        HIP(hipMemcpyAsync(logits.data(), d_logits, size_t(vocab) * sizeof(float),
                           hipMemcpyDeviceToHost, stream_.handle));
        HIP(hipStreamSynchronize(stream_.handle));
        std::vector<int32_t> idx(vocab);
        for (int i = 0; i < vocab; ++i)
            idx[i] = i;
        int k_limit = (cfg.top_k > 0 && cfg.top_k < vocab) ? cfg.top_k : vocab;
        std::partial_sort(idx.begin(), idx.begin() + k_limit, idx.end(), [&](int a, int b) {
            return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
        });
        float max_v = logits[idx[0]];
        std::vector<double> probs(k_limit);
        double sum_e = 0.0;
        for (int i = 0; i < k_limit; ++i) {
            double p = std::exp(double(logits[idx[i]] - max_v) / double(cfg.temperature));
            probs[i] = p;
            sum_e += p;
        }
        double inv = 1.0 / sum_e;
        int keep = k_limit;
        double kept_sum = 0.0;
        for (int i = 0; i < k_limit; ++i) {
            probs[i] *= inv;
            kept_sum += probs[i];
            if (kept_sum >= double(cfg.top_p)) {
                keep = i + 1;
                break;
            }
        }
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        uint64_t rnd = state * 0x2545F4914F6CDD1DULL;
        HIP(hipMemcpyAsync(scratch_ptr<uint64_t>(ws_.off_rng_state), &state, sizeof(state),
                           hipMemcpyHostToDevice, stream_.handle));
        HIP(hipStreamSynchronize(stream_.handle));
        double u = double(rnd >> 11) * (1.0 / double(1ULL << 53));
        double target = u * kept_sum;
        double cum = 0.0;
        for (int i = 0; i < keep; ++i) {
            cum += probs[i];
            if (cum >= target)
                return idx[i];
        }
        return idx[0];
    }

    // Enqueue 1 full M=1 decode step + GPU sampling + epilogue using only device-resident buffers.
    // Must contain zero host allocations, zero host-device copies, and zero stream synchronizations
    // so it is safely capturable into a HIP Graph.
    void enqueue_decode_step(AttentionSplits splits, const SamplerConfig &sampler,
                             bool can_use_fused_greedy) {
        int32_t *d_decode_pos = scratch_ptr<int32_t>(ws_.off_decode_pos);
        int32_t *d_decode_tok = scratch_ptr<int32_t>(ws_.off_decode_tok);
        const double *d_rope_freq = scratch_ptr<double>(ws_.off_rope_freq);

        float *d_x = scratch_ptr<float>(ws_.off_x);
        float *d_norm = scratch_ptr<float>(ws_.off_norm_out);
        int8_t *d_a8 = scratch_ptr<int8_t>(ws_.off_a8_codes);
        int32_t *d_sums = scratch_ptr<int32_t>(ws_.off_a8_sums);
        float *d_sx = scratch_ptr<float>(ws_.off_a8_sx);

        float *d_qkvg = scratch_ptr<float>(ws_.off_qkvg);
        float *d_q = scratch_ptr<float>(ws_.off_q);
        float *d_attn_out = scratch_ptr<float>(ws_.off_attn_out);
        float *d_pm = scratch_ptr<float>(ws_.off_splitk_m);
        float *d_pl = scratch_ptr<float>(ws_.off_splitk_l);
        float *d_po = scratch_ptr<float>(ws_.off_splitk_o);
        float *d_o_out = scratch_ptr<float>(ws_.off_o_out);

        float *d_gate_up = scratch_ptr<float>(ws_.off_gate_up);
        float *d_swiglu = scratch_ptr<float>(ws_.off_swiglu);
        float *d_swiglu_peaks = scratch_ptr<float>(ws_.off_swiglu_peaks);
        float *d_down = scratch_ptr<float>(ws_.off_down);
        float *d_logits = scratch_ptr<float>(ws_.off_logits);
        int32_t *d_out_id = scratch_ptr<int32_t>(ws_.off_out_id);

        if (lora_ != nullptr && lora_->has_embed()) {
            hipLaunchKernelGGL(embed_lookup_lora_norm, dim3(1), dim3(256), 0, stream_.handle,
                               embed_codes_, embed_meta_, d_decode_tok, lora_->embed_a(),
                               lora_->embed_b_t(), lora_->rank(), lora_scale_, 1,
                               int(WorkspacePlan::kHidden), d_x);
        } else {
            hipLaunchKernelGGL(embed_lookup_norm, dim3(1), dim3(256), 0, stream_.handle,
                               embed_codes_, embed_meta_, d_decode_tok, 1,
                               int(WorkspacePlan::kHidden), d_x);
        }
        hipLaunchKernelGGL(batched_rmsnorm_a8, dim3(1), dim3(256), 0, stream_.handle, d_x,
                           layers_[0].in_norm, 1, int(WorkspacePlan::kHidden), 1e-5f, true, d_norm,
                           d_sx, d_a8, d_sums);

        for (int i = 0; i < int(WorkspacePlan::kLayers); ++i) {
            const auto &lw = layers_[size_t(i)];
            bool local = (i % 4) != 3;
            int slots = local ? plan_.ring : plan_.capacity;
            int layer_splits = local ? splits.local : splits.global;
            int layer_seg = local ? 0 : splits.global_seg;
            __half *k_cache = kv_ptr(i, false);
            __half *v_cache = kv_ptr(i, true);

            project(lw.qkvg_codes, lw.qkvg_meta, reinterpret_cast<const uint32_t *>(d_a8),
                    WorkspacePlan::kHidden / 4, d_sums, WorkspacePlan::kHidden / 256, d_sx, 1,
                    8704, WorkspacePlan::kHidden, d_qkvg, 8704);
            if (!local && kv_mode_ == KvMode::GlobalQ4) {
                KvQ4Group *k_q4 = kv_global_q4_ptr(i, false);
                KvQ4Group *v_q4 = kv_global_q4_ptr(i, true);
                hipLaunchKernelGGL(qkv_norm_kv_write_global_q4_devpos, dim3(36, 1), dim3(64), 0,
                                   stream_.handle, d_qkvg, d_q, k_q4, v_q4, d_decode_pos);
                attend(d_q, k_q4, v_q4, d_qkvg, d_attn_out, d_pm, d_pl, d_po, 0, 1, d_decode_pos, slots,
                       local, layer_splits, false, false, layer_seg);
            } else {
                hipLaunchKernelGGL(qkv_norm_rope_kv_write_devpos, dim3(36, 1), dim3(64), 0,
                                   stream_.handle, d_qkvg, d_q, k_cache, v_cache, d_decode_pos,
                                   d_rope_freq, slots, local);
                attend(d_q, k_cache, v_cache, d_qkvg, d_attn_out, d_pm, d_pl, d_po, 0, 1, d_decode_pos,
                       slots, local, layer_splits);
            }
            finish_decode_attention(layer_splits, d_pm, d_pl, d_po, d_qkvg, d_attn_out,
                                    d_sx, d_a8, d_sums);
            project(lw.o_codes, lw.o_meta, reinterpret_cast<const uint32_t *>(d_a8), 4096 / 4,
                    d_sums, 4096 / 256, d_sx, 1, WorkspacePlan::kHidden, 4096, d_o_out,
                    WorkspacePlan::kHidden);
            if (lora_ != nullptr) {
                launch_lora_proj(d_attn_out, lora_->o_a(i), lora_->o_b_t(i), d_o_out, 1u,
                                 unsigned(WorkspacePlan::kHidden), 4096u);
            }
            hipLaunchKernelGGL(batched_post_norm_res_pre_norm_a8, dim3(1), dim3(kNormThreads), 0,
                               stream_.handle, d_o_out, lw.post_attn_norm, d_x, lw.pre_ffn_norm, 1,
                               1e-8f, 1e-5f, true, d_sx, d_a8, d_sums);

            project(lw.gate_up_codes, lw.gate_up_meta, reinterpret_cast<const uint32_t *>(d_a8),
                    WorkspacePlan::kHidden / 4, d_sums, WorkspacePlan::kHidden / 256, d_sx, 1,
                    WorkspacePlan::kGateUpCols, WorkspacePlan::kHidden, d_gate_up,
                    WorkspacePlan::kGateUpCols);
            launch_swiglu_a8(stream_.handle, d_gate_up, 1, WorkspacePlan::kFfnHidden,
                              d_swiglu, d_swiglu_peaks, d_sx, d_a8, d_sums);
            project(lw.down_codes, lw.down_meta, reinterpret_cast<const uint32_t *>(d_a8),
                    WorkspacePlan::kFfnHidden / 4, d_sums, WorkspacePlan::kFfnHidden / 256, d_sx, 1,
                    WorkspacePlan::kHidden, WorkspacePlan::kFfnHidden, d_down,
                    WorkspacePlan::kHidden);
            if (lora_ != nullptr) {
                launch_lora_proj(d_swiglu, lora_->down_a(i), lora_->down_b_t(i), d_down, 1u,
                                 unsigned(WorkspacePlan::kHidden),
                                 unsigned(WorkspacePlan::kFfnHidden));
            }

            const float *next_w = (i + 1 < int(WorkspacePlan::kLayers))
                                      ? layers_[size_t(i + 1)].in_norm
                                      : final_norm_;
            bool next_centered = (i + 1 < int(WorkspacePlan::kLayers));
            hipLaunchKernelGGL(batched_post_norm_res_pre_norm_a8, dim3(1), dim3(kNormThreads), 0,
                               stream_.handle, d_down, lw.post_ffn_norm, d_x, next_w, 1, 1e-8f, 1e-5f,
                               next_centered, d_sx, d_a8, d_sums);
        }

        if (can_use_fused_greedy) {
            int num_blocks = (vocab + 15) / 16;
            hipLaunchKernelGGL(tiled_lm_head_greedy_stage1, dim3(num_blocks), dim3(128), 0,
                               stream_.handle, lm_head_codes_, lm_head_meta_,
                               reinterpret_cast<const uint32_t *>(d_a8), d_sums, d_sx, vocab,
                               d_sample_vals_.as<float>(), d_sample_ids_.as<int32_t>());
            hipLaunchKernelGGL(greedy_stage2, dim3(1), dim3(256), 0, stream_.handle,
                               d_sample_vals_.as<float>(), d_sample_ids_.as<int32_t>(), num_blocks,
                               d_out_id, nullptr);
        } else {
            launch_projection<kProjectionRows>(stream_.handle, lm_head_codes_, lm_head_meta_,
                              reinterpret_cast<const uint32_t *>(d_a8), WorkspacePlan::kHidden / 4,
                              d_sums, WorkspacePlan::kHidden / 256, d_sx, 1, vocab,
                              WorkspacePlan::kHidden, d_logits, vocab);
            hipLaunchKernelGGL(apply_softcap, dim3((vocab + 255) / 256), dim3(256), 0,
                               stream_.handle, d_logits, size_t(vocab));
            if (sampler.temperature <= 0.0f || sampler.top_k == 1) {
                int num_blocks = (vocab + 255) / 256;
                hipLaunchKernelGGL(logits_argmax_stage1, dim3(num_blocks), dim3(256), 0,
                                   stream_.handle, d_logits, vocab, d_sample_vals_.as<float>(),
                                   d_sample_ids_.as<int32_t>());
                hipLaunchKernelGGL(greedy_stage2, dim3(1), dim3(256), 0, stream_.handle,
                                   d_sample_vals_.as<float>(), d_sample_ids_.as<int32_t>(),
                                   num_blocks, d_out_id, nullptr);
            } else {
                constexpr int kStage1Blocks = 64;
                hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_stage1<64>), dim3(kStage1Blocks), dim3(256),
                                   0, stream_.handle, d_logits, vocab, sampler.top_k,
                                   d_sample_vals_.as<float>(), d_sample_ids_.as<int32_t>());
                hipLaunchKernelGGL(topk_topp_sample_stage2, dim3(1), dim3(256), 0, stream_.handle,
                                   d_sample_vals_.as<float>(), d_sample_ids_.as<int32_t>(),
                                   kStage1Blocks * sampler.top_k, sampler.top_k, sampler.temperature,
                                   sampler.top_p, scratch_ptr<uint64_t>(ws_.off_rng_state),
                                   d_out_id);
            }
        }

        hipLaunchKernelGGL(decode_step_epilogue, dim3(1), dim3(1), 0, stream_.handle, d_decode_pos,
                           d_decode_tok, d_out_id, mapped_token_);
    }

    int decode_step_launch_count(AttentionSplits splits, bool can_use_fused_greedy) const {
        auto separate_reduce = [&](int n) { return n > 1 && !fuse_decode_attention(n); };
        int extra_splitk = (separate_reduce(splits.local) ? int(WorkspacePlan::kLocalLayers) : 0) +
                           (separate_reduce(splits.global) ? int(WorkspacePlan::kGlobalLayers) : 0);
        int lm_launches = can_use_fused_greedy ? 2 : 4;
        int extra_lora = (lora_ != nullptr) ? (52 * 4) : 0;
        return 2 + 52 * 11 + extra_splitk + lm_launches + extra_lora + 1;
    }

    bool run_decode_device_step(int pos, const SamplerConfig &sampler) {
        const auto splits = splits_for(pos);
        bool is_greedy = (sampler.temperature <= 0.0f || sampler.top_k == 1);
        bool can_fused_greedy = is_greedy;
        DecodeGraphKey key{kv_mode_,
                           splits,
                           can_fused_greedy,
                           is_greedy,
                           is_greedy ? 0 : sampler.top_k,
                           is_greedy ? 0.0f : sampler.temperature,
                           is_greedy ? 1.0f : sampler.top_p,
                           lora_,
                           lora_scale_};

        if (hip_graph_enabled_ && !hip_graph_failed_) {
            if (!decode_graph_exec_ || decode_graph_key_ != key) {
                invalidate_graph();
                hipGraph_t graph = nullptr;
                hipError_t err =
                    hipStreamBeginCapture(stream_.handle, hipStreamCaptureModeThreadLocal);
                if (err == hipSuccess) {
                    enqueue_decode_step(splits, sampler, can_fused_greedy);
                    err = hipStreamEndCapture(stream_.handle, &graph);
                }
                if (err == hipSuccess && graph != nullptr) {
                    err = hipGraphInstantiate(&decode_graph_exec_, graph, nullptr, nullptr, 0);
                    (void)hipGraphDestroy(graph);
                    graph = nullptr;
                } else if (graph != nullptr) {
                    (void)hipGraphDestroy(graph);
                    graph = nullptr;
                }
                if (err != hipSuccess || !decode_graph_exec_) {
                    invalidate_graph();
                    hip_graph_failed_ = true;
                    (void)hipGetLastError();
                    enqueue_decode_step(splits, sampler, can_fused_greedy);
                    return !can_fused_greedy;
                }
                decode_graph_key_ = key;
                ++graph_captures_;
            }
            hipError_t lerr = hipGraphLaunch(decode_graph_exec_, stream_.handle);
            if (lerr != hipSuccess) {
                invalidate_graph();
                hip_graph_failed_ = true;
                (void)hipGetLastError();
                enqueue_decode_step(splits, sampler, can_fused_greedy);
                return !can_fused_greedy;
            }
            ++graph_replays_;
            return !can_fused_greedy;
        }

        enqueue_decode_step(splits, sampler, can_fused_greedy);
        return !can_fused_greedy;
    }

    KvTransfer transfer(size_t pinned_l2_cap_bytes = 0) {
        return KvTransfer(d_kv_.ptr, ws_, stream_.handle, d_vram_cache_.ptr,
                          ws_.kv_cache_vram_bytes, scratch_ptr<float>(ws_.off_logits),
                          pinned_l2_cap_bytes);
    }
    bool rewind_target_tail(std::span<const int> prompt) {
        if (!prefix_.rewind_last_chunk(prefix_key(), prompt))
            return false;
        if (sparse_)
            sparse_->truncate(0);
        // A divergent request used to start with reset(). Preserve its RNG state semantics.
        reset_sampler();
        invalidate_graph();
        return true;
    }

    const PrefixState &active_prefix() const { return prefix_; }
    void reset_sampler() { rng_initialized_ = false; }

    SessionCache::State snapshot(const DFlashDrafter *drafter = nullptr,
                                 KvTransfer *transfer = nullptr) {
        SessionCache::State state{prefix_, {}, 0, rng_seed_, rng_initialized_, 0, {}, {}};
        bool need_sync = false;
        const bool l1_active = (transfer && transfer->vram_capacity() > 0);
        if (prefix_.has_logits() && !l1_active) {
            state.logits.resize(vocab);
            HIP(hipMemcpyAsync(state.logits.data(), scratch_ptr<float>(ws_.off_logits),
                               vocab * sizeof(float), hipMemcpyDeviceToHost, stream_.handle));
            need_sync = true;
        }
        if (rng_initialized_) {
            HIP(hipMemcpyAsync(&state.rng, scratch_ptr<uint64_t>(ws_.off_rng_state), sizeof(state.rng),
                               hipMemcpyDeviceToHost, stream_.handle));
            need_sync = true;
        }
        if (need_sync)
            HIP(hipStreamSynchronize(stream_.handle));
        if (drafter && transfer && transfer->has_assistant() &&
            drafter->ctx_len() == prefix_.position() && drafter->ctx_len() > 0) {
            state.assistant_ctx_len = drafter->ctx_len();
            state.assistant_revision = drafter->revision();
            // When an L1 HBM2 cache pool is active, let SessionCache::save copy D2D into L1
            // (and demote to L2 Host RAM automatically only when L1 cannot fit it).
            if (!l1_active) {
                state.assistant_kv.resize(transfer->assistant_bytes(state.assistant_ctx_len));
                transfer->copy_assistant(state.assistant_ctx_len, state.assistant_kv.data(), false);
            }
        }
        return state;
    }

    void restore_snapshot(const SessionCache::State &state, DFlashDrafter *drafter = nullptr,
                          KvTransfer *transfer = nullptr) {
        const bool l1_active = (transfer && transfer->vram_capacity() > 0);
        bool need_sync = false;
        if (state.prefix.has_logits()) {
            if (state.logits.empty() && l1_active) {
                // Logits were already restored straight into GPU scratch via L1 D2D.
            } else {
                if (state.logits.size() != vocab)
                    throw std::invalid_argument("invalid logits");
                HIP(hipMemcpyAsync(scratch_ptr<float>(ws_.off_logits), state.logits.data(),
                                   vocab * sizeof(float), hipMemcpyHostToDevice, stream_.handle));
                need_sync = true;
            }
        }
        if (state.initialized) {
            HIP(hipMemcpyAsync(scratch_ptr<uint64_t>(ws_.off_rng_state), &state.rng, sizeof(state.rng),
                               hipMemcpyHostToDevice, stream_.handle));
            need_sync = true;
        }
        if (need_sync)
            HIP(hipStreamSynchronize(stream_.handle));
        if (sparse_)
            sparse_->truncate(0);
        prefix_.restore(state.prefix);
        rng_initialized_ = state.initialized;
        rng_seed_ = state.seed;
        if (drafter) {
            const bool assistant_meta_ok =
                transfer && transfer->has_assistant() &&
                state.assistant_ctx_len == state.prefix.position() &&
                state.assistant_ctx_len > 0 && state.assistant_revision == drafter->revision();
            if (assistant_meta_ok && state.assistant_kv.empty() && l1_active) {
                // Assistant ring was already restored straight from L1 VRAM slab via D2D.
                drafter->set_ctx_len(state.assistant_ctx_len);
            } else if (assistant_meta_ok && !state.assistant_kv.empty() &&
                       state.assistant_kv.size() ==
                           transfer->assistant_bytes(state.assistant_ctx_len)) {
                transfer->copy_assistant(state.assistant_ctx_len,
                                         const_cast<uint8_t *>(state.assistant_kv.data()), true);
                drafter->set_ctx_len(state.assistant_ctx_len);
            } else {
                drafter->reset();
            }
        }
    }

    std::vector<int> generate_tokens(std::span<const int> prompt, int limit,
                                     const SamplerConfig &sampler, RunStats *stats = nullptr,
                                     std::function<void(bool)> checkpoint = {},
                                     std::function<bool(int)> emit = {}) {
        if (limit < 1)
            throw std::invalid_argument("expected positive generation limit");
        if (sampler.temperature < 0.0f || sampler.top_k < 0 || sampler.top_p <= 0.0f ||
            sampler.top_p > 1.0f)
            throw std::invalid_argument("invalid sampler configuration");

        int cap0 = graph_captures_;
        int rep0 = graph_replays_;
        auto t_start = std::chrono::steady_clock::now();
        int reused = prefix_.prepare(prefix_key(), prompt, limit);
        auto suffix = prompt.subspan(size_t(reused));

        for (size_t off = 0; off < suffix.size(); off += size_t(plan_.chunk)) {
            auto sub = suffix.subspan(off, std::min(size_t(plan_.chunk), suffix.size() - off));
            prefix_.forward(sub, [&](int pos, std::span<const int> ids) {
                return forward_chunk(pos, ids, false, nullptr);
            });
            if (checkpoint)
                checkpoint(off + sub.size() == suffix.size());
        }
        int token = sample_token(sampler);
        auto t_first = std::chrono::steady_clock::now();

        std::vector<int> out;
        out.reserve(size_t(limit));
        out.push_back(token);
        if (emit && !emit(token))
            limit = int(out.size());

        bool is_greedy = (sampler.temperature <= 0.0f || sampler.top_k == 1);
        bool use_gpu_sampler = is_greedy || (sampler.top_k > 1 && sampler.top_k <= 64);
        std::vector<double> step_times_ms;
        step_times_ms.reserve(size_t(limit));

        if (use_gpu_sampler && token != eos && token != eot && int(out.size()) < limit) {
            int32_t h_pos = int32_t(prefix_.position());
            int32_t h_tok = int32_t(token);
            HIP(hipMemcpyAsync(scratch_ptr<int32_t>(ws_.off_decode_pos), &h_pos, sizeof(int32_t),
                               hipMemcpyHostToDevice, stream_.handle));
            HIP(hipMemcpyAsync(scratch_ptr<int32_t>(ws_.off_decode_tok), &h_tok, sizeof(int32_t),
                               hipMemcpyHostToDevice, stream_.handle));
            if (!is_greedy)
                sync_rng(sampler.seed);

            while (token != eos && token != eot && int(out.size()) < limit) {
                auto s0 = std::chrono::steady_clock::now();
                prefix_.forward(std::span<const int>(&token, 1), [&](int pos, std::span<const int>) {
                    return run_decode_device_step(pos, sampler);
                });
                HIP(hipStreamSynchronize(stream_.handle));
                auto s1 = std::chrono::steady_clock::now();
                step_times_ms.push_back(std::chrono::duration<double, std::milli>(s1 - s0).count());
                token = *host_token_;
                out.push_back(token);
                if (emit && !emit(token))
                    limit = int(out.size());
            }
        } else {
            while (token != eos && token != eot && int(out.size()) < limit) {
                auto s0 = std::chrono::steady_clock::now();
                prefix_.forward(std::span<const int>(&token, 1),
                                [&](int pos, std::span<const int> ids) {
                                    return forward_chunk(pos, ids, false, nullptr);
                                });
                token = sample_token(sampler);
                auto s1 = std::chrono::steady_clock::now();
                step_times_ms.push_back(std::chrono::duration<double, std::milli>(s1 - s0).count());
                out.push_back(token);
                if (emit && !emit(token)) limit = int(out.size());
            }
        }
        auto t_end = std::chrono::steady_clock::now();

        if (stats) {
            stats->cold_start_ms = cold_start_ms_;
            stats->ttft_ms = std::chrono::duration<double, std::milli>(t_first - t_start).count();
            stats->prefill_ms = stats->ttft_ms;
            stats->decode_ms = std::chrono::duration<double, std::milli>(t_end - t_first).count();
            stats->prompt_tokens = int(prompt.size());
            stats->prefill_tokens_run = int(suffix.size());
            stats->generated_tokens = int(out.size());
            stats->prefill_tok_s =
                (stats->prefill_ms > 0.0 && suffix.size() > 0)
                    ? (double(suffix.size()) * 1000.0 / stats->prefill_ms)
                    : 0.0;
            int decode_steps = int(out.size()) - 1;
            stats->decode_tok_s =
                (stats->decode_ms > 0.0 && decode_steps > 0)
                    ? (double(decode_steps) * 1000.0 / stats->decode_ms)
                    : 0.0;
            if (!step_times_ms.empty()) {
                std::sort(step_times_ms.begin(), step_times_ms.end());
                stats->decode_p50_ms = step_times_ms[step_times_ms.size() / 2];
                stats->decode_p95_ms = step_times_ms[std::min(step_times_ms.size() - 1,
                                                              (step_times_ms.size() * 95) / 100)];
            }
            stats->graph_captures = graph_captures_ - cap0;
            stats->graph_replays = graph_replays_ - rep0;
            const auto last_splits = splits_for(std::max(0, prefix_.position() - 1));
            stats->launches_per_decode_step =
                (use_gpu_sampler && hip_graph_enabled_ && !hip_graph_failed_ &&
                 stats->graph_replays > 0)
                    ? 1
                    : decode_step_launch_count(last_splits, is_greedy);
            size_t free_vram = 0, total_vram = 0;
            HIP(hipMemGetInfo(&free_vram, &total_vram));
            peak_vram_bytes_ = std::max(peak_vram_bytes_, total_vram - free_vram);
            stats->peak_vram_bytes = peak_vram_bytes_;
            stats->total_vram_bytes = total_vram;
        }
        return out;
    }

    DecodeProfile profile_decode(int pos, int token_id, int steps = 32, bool use_graph = true) {
        DecodeProfile prof{};
        prof.mode = mode_name();
        prof.pos = pos;
        prof.steps = steps;
        prof.fused = true;
        prof.hip_graph = use_graph;

        if (pos < 0 || steps <= 0 || pos >= plan_.capacity - steps)
            throw std::invalid_argument("invalid profile_decode position or step count");
        plan_.validate(pos, std::span<const int>(&token_id, 1));
        prof.op_splits = splits_for(pos);

        Event ev0, ev1;
        auto time_op = [&](auto fn) -> double {
            HIP(hipEventRecord(ev0.handle, stream_.handle));
            fn();
            HIP(hipEventRecord(ev1.handle, stream_.handle));
            HIP(hipEventSynchronize(ev1.handle));
            float ms = 0.0f;
            HIP(hipEventElapsedTime(&ms, ev0.handle, ev1.handle));
            return double(ms) * 1000.0;
        };

        int32_t *d_decode_pos = scratch_ptr<int32_t>(ws_.off_decode_pos);
        int32_t *d_decode_tok = scratch_ptr<int32_t>(ws_.off_decode_tok);
        const double *d_rope_freq = scratch_ptr<double>(ws_.off_rope_freq);
        int32_t h_pos = int32_t(pos);
        int32_t h_id = int32_t(token_id);
        HIP(hipMemcpyAsync(d_decode_pos, &h_pos, sizeof(int32_t), hipMemcpyHostToDevice,
                           stream_.handle));
        HIP(hipMemcpyAsync(d_decode_tok, &h_id, sizeof(int32_t), hipMemcpyHostToDevice,
                           stream_.handle));

        float *d_x = scratch_ptr<float>(ws_.off_x);
        float *d_norm = scratch_ptr<float>(ws_.off_norm_out);
        int8_t *d_a8 = scratch_ptr<int8_t>(ws_.off_a8_codes);
        int32_t *d_sums = scratch_ptr<int32_t>(ws_.off_a8_sums);
        float *d_sx = scratch_ptr<float>(ws_.off_a8_sx);
        float *d_qkvg = scratch_ptr<float>(ws_.off_qkvg);
        float *d_q = scratch_ptr<float>(ws_.off_q);
        float *d_attn_out = scratch_ptr<float>(ws_.off_attn_out);
        float *d_pm = scratch_ptr<float>(ws_.off_splitk_m);
        float *d_pl = scratch_ptr<float>(ws_.off_splitk_l);
        float *d_po = scratch_ptr<float>(ws_.off_splitk_o);
        float *d_o_out = scratch_ptr<float>(ws_.off_o_out);
        float *d_gate_up = scratch_ptr<float>(ws_.off_gate_up);
        float *d_swiglu = scratch_ptr<float>(ws_.off_swiglu);
        float *d_swiglu_peaks = scratch_ptr<float>(ws_.off_swiglu_peaks);
        float *d_down = scratch_ptr<float>(ws_.off_down);
        int32_t *d_out_id = scratch_ptr<int32_t>(ws_.off_out_id);

        constexpr int kOpRepeats = 5;
        auto avg_op = [&](auto fn) -> double {
            fn();
            HIP(hipStreamSynchronize(stream_.handle));
            double sum = 0.0;
            for (int r = 0; r < kOpRepeats; ++r)
                sum += time_op(fn);
            return sum / double(kOpRepeats);
        };

        prof.embed_us = avg_op([&] {
            hipLaunchKernelGGL(embed_lookup_norm, dim3(1), dim3(256), 0, stream_.handle,
                               embed_codes_, embed_meta_, d_decode_tok, 1,
                               int(WorkspacePlan::kHidden), d_x);
        });

        auto profile_layer = [&](int layer_idx) -> LayerOpProfile {
            LayerOpProfile lp{};
            const auto &lw = layers_[size_t(layer_idx)];
            bool local = (layer_idx % 4) != 3;
            int slots = local ? plan_.ring : plan_.capacity;
            __half *k_cache = kv_ptr(layer_idx, false);
            __half *v_cache = kv_ptr(layer_idx, true);
            int splits = local ? prof.op_splits.local : prof.op_splits.global;
            int seg_keys = local ? 0 : prof.op_splits.global_seg;

            if (layer_idx == 0) {
                lp.in_norm_us = avg_op([&] {
                    hipLaunchKernelGGL(batched_rmsnorm_a8, dim3(1), dim3(256), 0, stream_.handle,
                                       d_x, lw.in_norm, 1, int(WorkspacePlan::kHidden), 1e-5f, true,
                                       d_norm, d_sx, d_a8, d_sums);
                });
            }
            lp.qkvg_us = avg_op([&] {
                project(lw.qkvg_codes, lw.qkvg_meta, reinterpret_cast<const uint32_t *>(d_a8),
                        WorkspacePlan::kHidden / 4, d_sums, WorkspacePlan::kHidden / 256, d_sx, 1,
                        8704, WorkspacePlan::kHidden, d_qkvg, 8704);
            });
            lp.qkv_rope_us = avg_op([&] {
                if (!local && kv_mode_ == KvMode::GlobalQ4) {
                    hipLaunchKernelGGL(qkv_norm_kv_write_global_q4_devpos, dim3(36, 1), dim3(64), 0,
                                       stream_.handle, d_qkvg, d_q, kv_global_q4_ptr(layer_idx, false),
                                       kv_global_q4_ptr(layer_idx, true), d_decode_pos);
                } else {
                    hipLaunchKernelGGL(qkv_norm_rope_kv_write_devpos, dim3(36, 1), dim3(64), 0,
                                       stream_.handle, d_qkvg, d_q, k_cache, v_cache, d_decode_pos,
                                       d_rope_freq, slots, local);
                }
            });
            lp.attn_us = avg_op([&] {
                if (!local && kv_mode_ == KvMode::GlobalQ4) {
                    attend(d_q, kv_global_q4_ptr(layer_idx, false), kv_global_q4_ptr(layer_idx, true),
                           d_qkvg, d_attn_out, d_pm, d_pl, d_po, 0, 1, d_decode_pos, slots, local,
                           splits, false, false, seg_keys);
                } else {
                    attend(d_q, k_cache, v_cache, d_qkvg, d_attn_out, d_pm, d_pl, d_po, 0, 1,
                           d_decode_pos, slots, local, splits);
                }
            });
            if (fuse_decode_attention(splits)) {
                // Include quantization in splitk_us when it shares the launch.
                lp.splitk_us = avg_op([&] {
                    finish_decode_attention(splits, d_pm, d_pl, d_po, d_qkvg, d_attn_out,
                                            d_sx, d_a8, d_sums);
                });
            } else {
                if (splits > 1) {
                    lp.splitk_us = avg_op([&] {
                        reduce_decode_attention(splits, d_pm, d_pl, d_po, d_qkvg, d_attn_out);
                    });
                }
                lp.a8_us = avg_op([&] {
                    hipLaunchKernelGGL(attention_a8, dim3(1), dim3(kAttentionA8Threads), 0, stream_.handle,
                                       d_attn_out, d_sx, d_a8, d_sums);
                });
            }
            lp.o_us = avg_op([&] {
                project(lw.o_codes, lw.o_meta, reinterpret_cast<const uint32_t *>(d_a8), 4096 / 4,
                        d_sums, 4096 / 256, d_sx, 1, WorkspacePlan::kHidden, 4096, d_o_out,
                        WorkspacePlan::kHidden);
            });
            lp.post_attn_us = avg_op([&] {
                hipLaunchKernelGGL(batched_post_norm_res_pre_norm_a8, dim3(1), dim3(kNormThreads), 0,
                                   stream_.handle, d_o_out, lw.post_attn_norm, d_x, lw.pre_ffn_norm, 1,
                                   1e-8f, 1e-5f, true, d_sx, d_a8, d_sums);
            });
            lp.gate_up_us = avg_op([&] {
                project(lw.gate_up_codes, lw.gate_up_meta,
                        reinterpret_cast<const uint32_t *>(d_a8), WorkspacePlan::kHidden / 4,
                        d_sums, WorkspacePlan::kHidden / 256, d_sx, 1, WorkspacePlan::kGateUpCols,
                        WorkspacePlan::kHidden, d_gate_up, WorkspacePlan::kGateUpCols);
            });
            lp.swiglu_us = avg_op([&] {
                launch_swiglu_a8(stream_.handle, d_gate_up, 1, WorkspacePlan::kFfnHidden,
                                  d_swiglu, d_swiglu_peaks, d_sx, d_a8, d_sums);
            });
            lp.down_us = avg_op([&] {
                project(lw.down_codes, lw.down_meta, reinterpret_cast<const uint32_t *>(d_a8),
                        WorkspacePlan::kFfnHidden / 4, d_sums, WorkspacePlan::kFfnHidden / 256,
                        d_sx, 1, WorkspacePlan::kHidden, WorkspacePlan::kFfnHidden, d_down,
                        WorkspacePlan::kHidden);
            });
            lp.post_ffn_us = avg_op([&] {
                hipLaunchKernelGGL(batched_post_norm_res_pre_norm_a8, dim3(1), dim3(kNormThreads), 0,
                                   stream_.handle, d_down, lw.post_ffn_norm, d_x,
                                   layers_[size_t(layer_idx + 1)].in_norm, 1, 1e-8f, 1e-5f, true, d_sx,
                                   d_a8, d_sums);
            });
            lp.sum_us = lp.in_norm_us + lp.qkvg_us + lp.qkv_rope_us + lp.attn_us + lp.splitk_us +
                        lp.a8_us + lp.o_us + lp.post_attn_us + lp.pre_ffn_us + lp.gate_up_us +
                        lp.swiglu_us + lp.down_us + lp.post_ffn_us;
            return lp;
        };

        prof.local_l0 = profile_layer(0);
        prof.global_l3 = profile_layer(3);

        prof.lm_head_us = avg_op([&] {
            int num_blocks = (vocab + 15) / 16;
            hipLaunchKernelGGL(tiled_lm_head_greedy_stage1, dim3(num_blocks), dim3(128), 0,
                               stream_.handle, lm_head_codes_, lm_head_meta_,
                               reinterpret_cast<const uint32_t *>(d_a8), d_sums, d_sx, vocab,
                               d_sample_vals_.as<float>(), d_sample_ids_.as<int32_t>());
            hipLaunchKernelGGL(greedy_stage2, dim3(1), dim3(256), 0, stream_.handle,
                               d_sample_vals_.as<float>(), d_sample_ids_.as<int32_t>(), num_blocks,
                               d_out_id, nullptr);
        });

        prof.projected_52_op_ms =
            (prof.embed_us + prof.local_l0.in_norm_us +
             39.0 * (prof.local_l0.sum_us - prof.local_l0.in_norm_us) +
             13.0 * prof.global_l3.sum_us + prof.final_norm_us + prof.lm_head_us +
             prof.softcap_us + prof.sample_us) /
            1000.0;

        bool prev_graph = hip_graph_enabled_;
        set_hip_graph(use_graph);
        SamplerConfig greedy_cfg{};

        // Re-seed device pos/tok and run one warmup step (which captures graph if enabled).
        HIP(hipMemcpyAsync(d_decode_pos, &h_pos, sizeof(int32_t), hipMemcpyHostToDevice,
                           stream_.handle));
        HIP(hipMemcpyAsync(d_decode_tok, &h_id, sizeof(int32_t), hipMemcpyHostToDevice,
                           stream_.handle));
        run_decode_device_step(pos, greedy_cfg);
        HIP(hipStreamSynchronize(stream_.handle));

        std::vector<double> gpu_times, wall_times;
        gpu_times.reserve(size_t(steps));
        wall_times.reserve(size_t(steps));
        for (int s = 0; s < steps; ++s) {
            int cur_pos = pos + 1 + s;
            auto w0 = std::chrono::steady_clock::now();
            HIP(hipEventRecord(ev0.handle, stream_.handle));
            run_decode_device_step(cur_pos, greedy_cfg);
            HIP(hipEventRecord(ev1.handle, stream_.handle));
            HIP(hipEventSynchronize(ev1.handle));
            auto w1 = std::chrono::steady_clock::now();
            float ms = 0.0f;
            HIP(hipEventElapsedTime(&ms, ev0.handle, ev1.handle));
            gpu_times.push_back(double(ms));
            wall_times.push_back(std::chrono::duration<double, std::milli>(w1 - w0).count());
        }

        // The timed steps cover pos+1 through pos+steps, possibly crossing a graph boundary.
        prof.hip_graph = use_graph && !hip_graph_failed_;
        prof.launches_per_step =
            prof.hip_graph ? 1 : decode_step_launch_count(splits_for(pos + steps), true);

        auto calc_stats = [](std::vector<double> v, double &mean, double &p50, double &p95) {
            double s = 0.0;
            for (double x : v)
                s += x;
            mean = s / double(v.size());
            std::sort(v.begin(), v.end());
            p50 = v[v.size() / 2];
            p95 = v[std::min(v.size() - 1, (v.size() * 95) / 100)];
        };
        calc_stats(gpu_times, prof.gpu_mean_ms, prof.gpu_p50_ms, prof.gpu_p95_ms);
        calc_stats(wall_times, prof.wall_mean_ms, prof.wall_p50_ms, prof.wall_p95_ms);
        prof.host_gap_ms = prof.wall_mean_ms - prof.gpu_mean_ms;
        prof.decode_tok_s = (prof.wall_mean_ms > 0.0) ? (1000.0 / prof.wall_mean_ms) : 0.0;
        set_hip_graph(prev_graph);
        return prof;
    }

    // Synthetic probes use neutral KV for the prefix. Q4 zero codes have
    // unit scale and zero offset. No prompt tokens are cached for reuse.
    void seed_probe_kv() {
        reset();
        HIP(hipMemsetAsync(d_kv_.ptr, 0, ws_.kv_total_bytes, stream_.handle));
        if (kv_mode_ == KvMode::GlobalQ4) {
            KvQ4Group clean{};
            clean.scale_bits = host_f32_to_f16_rtne(1.0f);
            clean.offset_bits = 0;
            size_t slots_groups = size_t(plan_.capacity) * kNumKVHeads * kKvQ4GroupsPerHead;
            std::vector<KvQ4Group> ones(std::min<size_t>(slots_groups, 65536), clean);
            for (int g = 0; g < int(WorkspacePlan::kGlobalLayers); ++g) {
                int layer = g * 4 + 3;
                for (bool is_v : {false, true}) {
                    KvQ4Group *dst = kv_global_q4_ptr(layer, is_v);
                    for (size_t off = 0; off < slots_groups; off += ones.size()) {
                        size_t n = std::min(ones.size(), slots_groups - off);
                        HIP(hipMemcpyAsync(dst + off, ones.data(), n * sizeof(KvQ4Group),
                                           hipMemcpyHostToDevice, stream_.handle));
                    }
                }
            }
        }
        HIP(hipStreamSynchronize(stream_.handle));
    }

    // For a single isolated CLI probe only. The synthetic portion has neutral KV
    // and no logits. Forward a full real window before any assistant reads it.
    void seed_generation_probe(std::span<const int> prompt, int suffix, int limit,
                               DFlashDrafter *drafter) {
        plan_.validate(0, prompt, limit);
        if (suffix < DFlashDrafter::kWindow || size_t(suffix) > prompt.size())
            throw std::invalid_argument("generation probe needs a full assistant window");
        seed_probe_kv();
        prefix_.prepare(prefix_key(), prompt, limit);
        auto synthetic = prompt.first(prompt.size() - suffix);
        while (!synthetic.empty()) {
            auto part = synthetic.first(std::min(synthetic.size(), size_t(plan_.chunk)));
            prefix_.forward(part, [](int, std::span<const int>) { return false; });
            synthetic = synthetic.subspan(part.size());
        }
        if (drafter)
            drafter->set_ctx_len(prefix_.position());
    }

    DecodeProfile bench_decode_at(int target_pos, int token_id, int steps = 8) {
        if (target_pos < 0 || steps <= 0 || target_pos >= plan_.capacity - steps)
            throw std::invalid_argument("invalid bench_decode_at position or step count");
        seed_probe_kv();
        return profile_decode(target_pos, token_id, steps, hip_graph_enabled_);
    }

    void ensure_dflash_buffers(bool taps = true) {
        if (taps && !d_dflash_taps_.ptr) {
            size_t need_taps = size_t(plan_.chunk) * DFlashDrafter::kTapHidden * sizeof(uint16_t);
            d_dflash_taps_.allocate(need_taps);
        }
        if (!d_dflash_swa_backup_.ptr) {
            d_dflash_swa_backup_.allocate(WorkspacePlan::kLocalLayers * 2u *
                                          size_t(DFlashDrafter::kMaxBlock) * 512u);
            size_t max_argmax_blocks = verify_argmax_blocks(kPaddedVocab);
            d_dflash_batch_vals_.allocate(size_t(DFlashDrafter::kMaxBlock) * max_argmax_blocks *
                                          sizeof(float));
            d_dflash_batch_ids_.allocate(size_t(DFlashDrafter::kMaxBlock) * max_argmax_blocks *
                                         sizeof(int32_t));
            d_dflash_batch_preds_.allocate(size_t(DFlashDrafter::kMaxBlock) * sizeof(int32_t));
            h_dflash_drafts_.allocate(size_t(DFlashDrafter::kMaxBlock) * sizeof(int32_t));
            h_dflash_preds_.allocate(size_t(DFlashDrafter::kMaxBlock) * sizeof(int32_t));
        }
    }

    // Run prefill capturing raw taps [L, 33280], commit to drafter, and dump GPU draft trace + taps
    // to `out_dir` for offline layer-by-layer parity checks against `tools/dflash_ref.py`.
    DFlashTrace dump_dflash_trace(DFlashDrafter &drafter, std::span<const int> prompt,
                                  int draft_block, const std::filesystem::path &out_dir) {
        if (draft_block != 16 && draft_block != 8 && draft_block != 4)
            throw std::invalid_argument("draft_block must be 4, 8, or 16");
        ensure_dflash_buffers();
        reset();
        drafter.reset();
        prefix_.prepare(prefix_key(), prompt, draft_block);

        std::filesystem::create_directories(out_dir);
        std::vector<uint16_t> all_taps;
        all_taps.reserve(prompt.size() * DFlashDrafter::kTapHidden);
        uint16_t *d_taps = d_dflash_taps_.as<uint16_t>();
        for (size_t off = 0; off < prompt.size(); off += size_t(plan_.chunk)) {
            auto sub = prompt.subspan(off, std::min(size_t(plan_.chunk), prompt.size() - off));
            prefix_.forward(sub, [&](int pos, std::span<const int> ids) {
                return forward_chunk(pos, ids, false, nullptr, d_taps);
            });
            size_t elems = sub.size() * DFlashDrafter::kTapHidden;
            size_t prev = all_taps.size();
            all_taps.resize(prev + elems);
            HIP(hipMemcpyAsync(all_taps.data() + prev, d_taps, elems * sizeof(uint16_t),
                               hipMemcpyDeviceToHost, stream_.handle));
            HIP(hipStreamSynchronize(stream_.handle));
            drafter.commit_context(stream_.handle, d_taps, int(sub.size()));
        }
        int anchor = sample_token(SamplerConfig{});
        DFlashTrace trace{};
        drafter.draft_block(stream_.handle, anchor, draft_block, nullptr, &trace);

        auto write_raw = [&](const char *name, const void *ptr, size_t bytes) {
            std::ofstream f(out_dir / name, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char *>(ptr), static_cast<std::streamsize>(bytes));
        };
        write_raw("taps_bf16.bin", all_taps.data(), all_taps.size() * sizeof(uint16_t));
        write_raw("embed.bin", trace.embed.data(), trace.embed.size() * sizeof(float));
        for (int i = 0; i < DFlashDrafter::kNumLayers; ++i) {
            std::string fn = "layer_" + std::to_string(i) + ".bin";
            write_raw(fn.c_str(), trace.layers[size_t(i)].data(),
                      trace.layers[size_t(i)].size() * sizeof(float));
        }
        write_raw("final_norm.bin", trace.final_norm.data(),
                  trace.final_norm.size() * sizeof(float));
        write_raw("logits.bin", trace.logits.data(), trace.logits.size() * sizeof(float));
        write_raw("cand_ids.bin", trace.cand_ids.data(), trace.cand_ids.size() * sizeof(int32_t));
        write_raw("unary_logits.bin", trace.unary_logits.data(),
                  trace.unary_logits.size() * sizeof(float));
        std::ofstream meta(out_dir / "meta.txt", std::ios::trunc);
        meta << "prompt_len=" << prompt.size() << "\nanchor=" << anchor
             << "\nblock_size=" << draft_block << "\ndrafts=";
        for (size_t i = 0; i < trace.drafts.size(); ++i)
            meta << (i ? "," : "") << trace.drafts[i];
        meta << "\n";
        return trace;
    }

    std::vector<int> generate_tokens_dflash(
        DFlashDrafter &drafter, std::span<const int> prompt, int limit, int draft_block,
        const SamplerConfig &sampler, DFlashStats *stats = nullptr,
        const std::vector<std::vector<int>> *forced_cycles = nullptr,
        bool adaptive_block = false, RunStats *run_stats = nullptr,
        std::function<void(bool)> checkpoint = {},
        std::function<bool(int)> emit = {}, bool record_gpu_events = true) {
        return generate_speculative(&drafter, prompt, limit, draft_block, sampler,
                                    {.adaptive_block = adaptive_block,
                                     .record_gpu_events = record_gpu_events,
                                     .forced_cycles = forced_cycles},
                                    stats, run_stats, checkpoint, emit);
    }

    std::vector<int> generate_speculative(
        DFlashDrafter *drafter, std::span<const int> prompt, int limit, int draft_block,
        const SamplerConfig &sampler, SpeculationOptions options, DFlashStats *stats = nullptr,
        RunStats *run_stats = nullptr, std::function<void(bool)> checkpoint = {},
        std::function<bool(int)> emit = {}) {
        const auto [adaptive_block, record_gpu_events, lookup, cost_policy, window_prefill,
                    checkpoint_tokens, tail_checkpoint, forced_cycles] = options;
        if (sampler.temperature < 0.0f || sampler.top_k < 0 || sampler.top_p <= 0.0f ||
            sampler.top_p > 1.0f)
            throw std::invalid_argument("invalid sampler configuration");
        if (limit < 1)
            throw std::invalid_argument("expected positive generation limit");
        if (draft_block != 16 && draft_block != 8 && draft_block != 4)
            throw std::invalid_argument("draft_block must be 4, 8, or 16");
        if (plan_.chunk < draft_block)
            throw std::invalid_argument("engine chunk must be >= draft_block");
        bool is_greedy = (sampler.temperature <= 0.0f || sampler.top_k == 1);
        if (!is_greedy)
            throw std::invalid_argument(
                "speculative decoding requires greedy sampling");

        if (!drafter && !lookup)
            throw std::invalid_argument("missing draft source");
        ensure_dflash_buffers(drafter != nullptr);
        const bool gpu_timing = (stats != nullptr && record_gpu_events);
        const int dcap0 = (drafter ? drafter->graph_captures() : graph_captures_);
        const int drep0 = (drafter ? drafter->graph_replays() : graph_replays_);
        auto t_start = std::chrono::steady_clock::now();

        int reused = prefix_.prepare(prefix_key(), prompt, limit);
        if (drafter && reused != drafter->ctx_len()) {
            prefix_.reset();
            drafter->reset();
            reused = prefix_.prepare(prefix_key(), prompt, limit);
        }
        auto suffix = prompt.subspan(size_t(reused));
        uint16_t *d_taps = drafter ? d_dflash_taps_.as<uint16_t>() : nullptr;
        // Assistant context KV is a per-token projection of target taps, with
        // no attention between prompt rows. Each snapshot needs a full SWA ring.
        int skip = 0;
        bool resume = false;
        double total_commit_ms = 0.0;
        for (size_t off = 0; off < suffix.size(); off += size_t(plan_.chunk)) {
            auto sub = suffix.subspan(off, std::min(size_t(plan_.chunk), suffix.size() - off));
            const int pos = reused + int(off);
            const bool drop = dflash_expired_prefix(int(suffix.size() - off), plan_.chunk,
                                                    DFlashDrafter::kWindow, drafter && window_prefill,
                                                    pos, checkpoint_tokens, tail_checkpoint) > 0;
            auto *taps = drop ? nullptr : d_taps;
            prefix_.forward(sub, [&](int pos, std::span<const int> ids) {
                return forward_chunk(pos, ids, false, nullptr, taps);
            });
            double cm = 0.0;
            if (drop) {
                skip += int(sub.size());
                resume = true;
            } else if (taps) {
                // Preserve absolute RoPE positions and modulo ring addresses.
                if (resume) {
                    drafter->set_ctx_len(pos);
                    resume = false;
                }
                drafter->commit_context(stream_.handle, taps, int(sub.size()),
                                        gpu_timing ? &cm : nullptr);
            }
            total_commit_ms += cm;
            if (checkpoint)
                checkpoint(off + sub.size() == suffix.size());
        }
        const double prefill_commit_ms = total_commit_ms;
        int anchor = sample_token(sampler);
        auto t_first = std::chrono::steady_clock::now();

        std::vector<int> out;
        out.reserve(size_t(limit));
        out.push_back(anchor);
        if (emit && !emit(anchor))
            limit = int(out.size());

        std::vector<double> cycle_times_ms;
        std::vector<double> step_times_ms;
        int cycles = 0;
        int total_proposed = 0;
        int total_accepted = 0;
        int total_bypass_steps = 0;
        AdaptiveDraftPolicy policy(draft_block);
        double sum_fwd_ms = 0.0;
        double sum_head_ms = 0.0;
        double sum_sel_ms = 0.0;
        double sum_verify_ms = 0.0;
        double sum_rollback_ms = 0.0;

        size_t layer_stride_u32 = ws_.kv_local_per_layer_kv_bytes / sizeof(uint32_t);
        uint32_t *kv_local = static_cast<uint32_t *>(d_kv_.ptr);

        Event ev_v0, ev_v1, ev_rb0, ev_rb1, ev_cm0, ev_cm1;
        DFlashTimingEvents dev_ev{};
        bool pending_rb_ev = false;
        bool pending_cm_ev = false;
        auto event_ms = [](hipEvent_t a, hipEvent_t b) {
            float ms = 0.0f;
            HIP(hipEventElapsedTime(&ms, a, b));
            return double(ms);
        };
        auto harvest_deferred = [&]() {
            if (pending_rb_ev) {
                sum_rollback_ms += event_ms(ev_rb0.handle, ev_rb1.handle);
                pending_rb_ev = false;
            }
            if (pending_cm_ev) {
                total_commit_ms += event_ms(ev_cm0.handle, ev_cm1.handle);
                pending_cm_ev = false;
            }
        };

        using Clock = std::chrono::steady_clock;
        auto elapsed_ms = [](auto start) {
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        };
        DraftCosts costs;
        int calibration_cycles = 0;
        double calibration_ms = 0;
        std::array<int, 3> block_cycles{};
        auto observe = [&](int pos, DraftChoice choice, double ms, int emitted) {
            if (costs.observe(pos, choice, ms / emitted)) {
                ++calibration_cycles;
                calibration_ms += ms;
            }
        };
        std::optional<PromptLookup> index;
        size_t indexed = 0;
        int lookup_hits = 0, lookup_accepted = 0;
        double lookup_ms = 0;
        bool device_ready = false;
        while (anchor != eos && anchor != eot && int(out.size()) < limit) {
            int verify_pos = prefix_.position();
            int cap_rem = plan_.capacity - verify_pos;
            if (cap_rem <= 0) {
                plan_.validate(verify_pos, std::span<const int>(&anchor, 1));
            }
            int rem_out = limit - int(out.size());
            bool is_forced = forced_cycles && size_t(cycles) < forced_cycles->size();
            auto c0 = Clock::now();
            const bool bypass = adaptive_block && !cost_policy && policy.in_bypass();
            const bool cost_bypass = cost_policy && costs.bypassing(verify_pos);
            if (cost_bypass)
                ++total_bypass_steps;
            std::span<const int> copy;
            if (lookup && !bypass && !cost_bypass && rem_out > 2 && !is_forced) {
                if (!index) {
                    index.emplace(int(prompt.size()) + limit);
                    index->append(prompt);
                }
                index->append(std::span(out).subspan(indexed));
                indexed = out.size();
                copy = index->draft();
                lookup_ms += elapsed_ms(c0);
            }
            int max_block = !adaptive_block || cost_policy ? draft_block : policy.current_block();
            if (!is_forced && !lookup && !cost_policy) {
                // Preserve the original DFlash tail and capacity guards.
                if (rem_out <= 3)
                    max_block = std::min(max_block, 4);
                else if (rem_out <= 7)
                    max_block = std::min(max_block, 8);
                if (cap_rem < max_block)
                    max_block = adaptive_block && cap_rem >= 8 ? 8 :
                                adaptive_block && cap_rem >= 4 ? 4 : 1;
            } else if (!is_forced) {
                while (max_block > 1 && (max_block > cap_rem || max_block > rem_out + 1))
                    max_block /= 2;
            }
            DraftChoice choice{};
            if (!bypass && (is_forced || rem_out > 2)) {
                if (cost_policy)
                    choice = costs.choose(verify_pos, int(copy.size()), drafter != nullptr, max_block);
                else if (!copy.empty()) {
                    int block = max_block;
                    while (block > int(copy.size()) + 1)
                        block /= 2;
                    choice = {DraftSource::Lookup, block};
                } else if (drafter)
                    choice = {DraftSource::Assistant, max_block};
            }
            if (choice.block < 4) {
                if (pending_rb_ev || pending_cm_ev) {
                    HIP(hipStreamSynchronize(stream_.handle));
                    harvest_deferred();
                }
                int done = 0;
                const int step_cap = bypass ? std::min(policy.bypass_remaining, plan_.chunk)
                                            : (drafter && rem_out <= 2 && !cost_policy ? rem_out : 1);
                while (done < step_cap && anchor != eos && anchor != eot &&
                       int(out.size()) < limit && prefix_.position() < plan_.capacity) {
                    auto s0 = std::chrono::steady_clock::now();
                    if (drafter) {
                        auto *tap_dst = d_taps + size_t(done) * DFlashDrafter::kTapHidden;
                        prefix_.forward(std::span<const int>(&anchor, 1),
                                        [&](int pos, std::span<const int> ids) {
                                            return forward_chunk(pos, ids, false, nullptr, tap_dst);
                                        });
                        anchor = sample_token(sampler);
                    } else {
                        if (!device_ready) {
                            HIP(hipMemcpyAsync(scratch_ptr<int32_t>(ws_.off_decode_pos), &verify_pos,
                                               sizeof(int), hipMemcpyHostToDevice, stream_.handle));
                            HIP(hipMemcpyAsync(scratch_ptr<int32_t>(ws_.off_decode_tok), &anchor,
                                               sizeof(int), hipMemcpyHostToDevice, stream_.handle));
                            device_ready = true;
                        }
                        prefix_.forward(std::span<const int>(&anchor, 1), [&](int pos, auto) {
                            return run_decode_device_step(pos, sampler);
                        });
                        HIP(hipStreamSynchronize(stream_.handle));
                        anchor = *host_token_;
                    }
                    auto s1 = std::chrono::steady_clock::now();
                    step_times_ms.push_back(
                        std::chrono::duration<double, std::milli>(s1 - s0).count());
                    out.push_back(anchor);
                    ++done;
                    if (bypass) {
                        ++total_bypass_steps;
                        policy.consume_bypass_step();
                    }
                    if (emit && !emit(anchor))
                        limit = int(out.size());
                }
                if (done > 0 && drafter) {
                    if (gpu_timing)
                        HIP(hipEventRecord(ev_cm0.handle, stream_.handle));
                    drafter->commit_context(stream_.handle, d_taps, done, nullptr);
                    if (gpu_timing) {
                        HIP(hipEventRecord(ev_cm1.handle, stream_.handle));
                        pending_cm_ev = true;
                    }
                }
                if (cost_policy) {
                    if (drafter)
                        HIP(hipStreamSynchronize(stream_.handle));
                    observe(verify_pos, {}, elapsed_ms(c0), 1);
                }
                continue;
            }
            device_ready = false;
            const int cur_block = choice.block;
            ++block_cycles[cur_block == 4 ? 0 : cur_block == 8 ? 1 : 2];
            const bool from_lookup = choice.source == DraftSource::Lookup;
            bool need_swa_backup = (verify_pos + cur_block > plan_.ring);
            std::vector<int> verify_ids(static_cast<size_t>(cur_block));
            verify_ids[0] = anchor;
            int32_t *preds = h_dflash_preds_.as<int32_t>();

            const bool device_draft = !is_forced && !from_lookup;
            if (device_draft) {
                drafter->draft_block_async(stream_.handle, anchor, cur_block,
                                           gpu_timing ? &dev_ev : nullptr);
                hipLaunchKernelGGL(dflash_pack_verify_ids_kernel, dim3(1), dim3(64), 0,
                                   stream_.handle, int32_t(anchor), drafter->draft_out_dev(),
                                   cur_block, scratch_ptr<int32_t>(ws_.off_ids));
            } else {
                auto drafts = from_lookup ? copy.first(cur_block - 1)
                                          : std::span<const int>((*forced_cycles)[size_t(cycles)]);
                if (int(drafts.size()) != cur_block - 1)
                    throw std::invalid_argument("forced_cycles entry size mismatch");
                std::copy(drafts.begin(), drafts.end(), verify_ids.begin() + 1);
            }

            // Both sources use the same target pass. Publish prefix metadata only after
            // the predictions and (for device drafts) the actual token IDs are available.
            if (need_swa_backup) {
                hipLaunchKernelGGL(dflash_backup_swa_slots_kernel,
                                   dim3(unsigned(cur_block), unsigned(WorkspacePlan::kLocalLayers * 2)),
                                   dim3(128), 0, stream_.handle, kv_local, layer_stride_u32,
                                   verify_pos, plan_.ring, d_dflash_swa_backup_.as<uint32_t>());
            }
            if (gpu_timing)
                HIP(hipEventRecord(ev_v0.handle, stream_.handle));
            try {
                auto host_ids = device_draft ? std::span<const int>{} : std::span<const int>(verify_ids);
                bool logits = forward_chunk(verify_pos, host_ids, true, nullptr, d_taps,
                                            d_dflash_batch_preds_.as<int32_t>(), device_draft,
                                            cur_block);
                if (gpu_timing)
                    HIP(hipEventRecord(ev_v1.handle, stream_.handle));
                if (device_draft)
                    HIP(hipMemcpyAsync(h_dflash_drafts_.ptr, drafter->draft_out_dev(),
                                       size_t(cur_block - 1) * sizeof(int32_t), hipMemcpyDeviceToHost,
                                       stream_.handle));
                HIP(hipMemcpyAsync(preds, d_dflash_batch_preds_.ptr,
                                   size_t(cur_block) * sizeof(int32_t), hipMemcpyDeviceToHost,
                                   stream_.handle));
                HIP(hipStreamSynchronize(stream_.handle));
                if (device_draft)
                    std::copy_n(h_dflash_drafts_.as<int32_t>(), cur_block - 1, verify_ids.begin() + 1);
                prefix_.forward(verify_ids, [&](int, std::span<const int>) { return logits; });
            } catch (...) {
                prefix_.reset();
                throw;
            }
            if (gpu_timing) {
                harvest_deferred();
                if (device_draft) {
                    sum_fwd_ms += event_ms(dev_ev.ev_start.handle, dev_ev.ev_fwd.handle);
                    sum_head_ms += event_ms(dev_ev.ev_fwd.handle, dev_ev.ev_head.handle);
                    sum_sel_ms += event_ms(dev_ev.ev_head.handle, dev_ev.ev_sel.handle);
                }
                sum_verify_ms += event_ms(ev_v0.handle, ev_v1.handle);
            }

            int n_match = 0;
            while (n_match < cur_block - 1 &&
                   preds[size_t(n_match)] == verify_ids[size_t(n_match + 1)]) {
                ++n_match;
            }
            int emitted = 0;
            bool cancelled_emit = false;
            for (int j = 0; j <= n_match; ++j) {
                if (int(out.size()) >= limit)
                    break;
                int tok = preds[size_t(j)];
                out.push_back(tok);
                ++emitted;
                anchor = tok;
                if (emit && !emit(tok)) {
                    limit = int(out.size());
                    cancelled_emit = true;
                }
                if (tok == eos || tok == eot || cancelled_emit)
                    break;
            }
            int kv_commit = emitted;
            int accepted = std::max(0, kv_commit - 1);
            if (from_lookup) {
                ++lookup_hits;
                lookup_accepted += std::min(n_match, emitted);
            }
            total_proposed += (cur_block - 1);
            total_accepted += accepted;

            if (kv_commit < cur_block) {
                if (gpu_timing)
                    HIP(hipEventRecord(ev_rb0.handle, stream_.handle));
                prefix_.rollback(size_t(verify_pos + kv_commit));
                if (need_swa_backup) {
                    hipLaunchKernelGGL(dflash_restore_swa_slots_kernel,
                                       dim3(unsigned(cur_block - kv_commit),
                                            unsigned(WorkspacePlan::kLocalLayers * 2)),
                                       dim3(128), 0, stream_.handle, kv_local, layer_stride_u32,
                                       verify_pos, kv_commit, cur_block, plan_.ring,
                                       d_dflash_swa_backup_.as<uint32_t>());
                }
                if (gpu_timing) {
                    HIP(hipEventRecord(ev_rb1.handle, stream_.handle));
                    pending_rb_ev = true;
                }
            }
            if (drafter) {
                if (gpu_timing)
                    HIP(hipEventRecord(ev_cm0.handle, stream_.handle));
                drafter->commit_context(stream_.handle, d_taps, kv_commit, nullptr);
                if (gpu_timing) {
                    HIP(hipEventRecord(ev_cm1.handle, stream_.handle));
                    pending_cm_ev = true;
                }
            }
            if (adaptive_block && !cost_policy && !from_lookup)
                policy.observe(accepted);
            if (cost_policy) {
                HIP(hipStreamSynchronize(stream_.handle));
                observe(verify_pos, choice, elapsed_ms(c0), emitted);
            }

            auto c1 = std::chrono::steady_clock::now();
            double cycle_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();
            cycle_times_ms.push_back(cycle_ms);
            if (emitted > 0) {
                double per_tok = cycle_ms / double(emitted);
                for (int k = 0; k < emitted; ++k)
                    step_times_ms.push_back(per_tok);
            }
            ++cycles;
        }
        if (pending_rb_ev || pending_cm_ev) {
            HIP(hipStreamSynchronize(stream_.handle));
            harvest_deferred();
        }
        auto t_end = std::chrono::steady_clock::now();

        size_t free_vram = 0, total_vram = 0;
        if (stats || run_stats) {
            HIP(hipMemGetInfo(&free_vram, &total_vram));
            peak_vram_bytes_ = std::max(peak_vram_bytes_, total_vram - free_vram);
        }
        if (stats) {
            stats->skipped_prefill_tokens = skip;
            stats->calibration_cycles = calibration_cycles;
            stats->calibration_ms = calibration_ms;
            stats->block_cycles = block_cycles;
            stats->lookup_hits = lookup_hits;
            stats->lookup_accepted = lookup_accepted;
            stats->lookup_ms = lookup_ms;
            stats->block_size = adaptive_block ? 0 : draft_block;
            stats->bypass_steps = total_bypass_steps;
            stats->block_transitions = adaptive_block ? policy.transitions : 0;
            stats->prompt_tokens = int(prompt.size());
            stats->generated_tokens = int(out.size());
            stats->cycles = cycles;
            stats->total_proposed = total_proposed;
            stats->total_accepted_drafts = total_accepted;
            stats->accept_rate =
                (total_proposed > 0) ? (double(total_accepted) / double(total_proposed)) : 0.0;
            int decode_steps = int(out.size()) - 1;
            stats->mean_tokens_per_cycle =
                (cycles > 0) ? (double(decode_steps) / double(cycles)) : 0.0;
            stats->prefill_ms = std::chrono::duration<double, std::milli>(t_first - t_start).count();
            stats->decode_ms = std::chrono::duration<double, std::milli>(t_end - t_first).count();
            stats->decode_tok_s =
                (stats->decode_ms > 0.0 && decode_steps > 0)
                    ? (double(decode_steps) * 1000.0 / stats->decode_ms)
                    : 0.0;
            if (!cycle_times_ms.empty()) {
                std::sort(cycle_times_ms.begin(), cycle_times_ms.end());
                stats->cycle_p50_ms = cycle_times_ms[cycle_times_ms.size() / 2];
                stats->cycle_p95_ms = cycle_times_ms[std::min(cycle_times_ms.size() - 1,
                                                              (cycle_times_ms.size() * 95) / 100)];
            }
            stats->prefill_commit_ms = prefill_commit_ms;
            stats->draft_commit_ms = total_commit_ms;
            stats->draft_fwd_ms = sum_fwd_ms;
            stats->draft_head_ms = sum_head_ms;
            stats->draft_selector_ms = sum_sel_ms;
            stats->target_verify_ms = sum_verify_ms;
            stats->rollback_ms = sum_rollback_ms;
            stats->peak_vram_bytes = peak_vram_bytes_;
        }
        if (run_stats) {
            run_stats->cold_start_ms = cold_start_ms_;
            run_stats->ttft_ms = std::chrono::duration<double, std::milli>(t_first - t_start).count();
            run_stats->prefill_ms = run_stats->ttft_ms;
            run_stats->decode_ms = std::chrono::duration<double, std::milli>(t_end - t_first).count();
            run_stats->prompt_tokens = int(prompt.size());
            run_stats->prefill_tokens_run = int(suffix.size());
            run_stats->generated_tokens = int(out.size());
            run_stats->prefill_tok_s =
                (run_stats->prefill_ms > 0.0 && suffix.size() > 0)
                    ? (double(suffix.size()) * 1000.0 / run_stats->prefill_ms)
                    : 0.0;
            int decode_steps = int(out.size()) - 1;
            run_stats->decode_tok_s =
                (run_stats->decode_ms > 0.0 && decode_steps > 0)
                    ? (double(decode_steps) * 1000.0 / run_stats->decode_ms)
                    : 0.0;
            if (!step_times_ms.empty()) {
                std::sort(step_times_ms.begin(), step_times_ms.end());
                run_stats->decode_p50_ms = step_times_ms[step_times_ms.size() / 2];
                run_stats->decode_p95_ms =
                    step_times_ms[std::min(step_times_ms.size() - 1,
                                           (step_times_ms.size() * 95) / 100)];
            }
            run_stats->graph_captures = (drafter ? drafter->graph_captures() : graph_captures_) - dcap0;
            run_stats->graph_replays = (drafter ? drafter->graph_replays() : graph_replays_) - drep0;
            run_stats->launches_per_decode_step = (run_stats->graph_replays > 0) ? 1 : 0;
            run_stats->peak_vram_bytes = peak_vram_bytes_;
            run_stats->total_vram_bytes = total_vram;
        }
        return out;
    }
};

} // namespace muse
