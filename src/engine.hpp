#pragma once
#include "container.hpp"
#include "vision.hpp"
#include "layer_trace.hpp"
#include "device.hpp"
#include "dflash.hpp"
#include "dispatch_gemm.hpp"
#include "attention_kernels.hpp"
#include "lm_head_kernels.hpp"
#include "norm_a8.hpp"
#include "sampling_kernels.hpp"
#include "swiglu_a8.hpp"
#include "hip_bench.hpp"
#include "hip_graph_slot.hpp"
#include "kv_q4_kernels.hpp"
#include "lora.hpp"
#include "lora_kernels.hpp"
#include "prefill_attention.hpp"
#include "sparse_audit.hpp"
#include "prefix.hpp"
#include "speculative_scheduler.hpp"
#include "wave_attention.hpp"
#include "weight_upload.hpp"
#include "workspace.hpp"
#include "session_cache.hpp"
#include "session_coordinator.hpp"
#include "multi_serve.hpp"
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

struct StreamSyncGuard {
    hipStream_t stream;
    ~StreamSyncGuard() noexcept {
        if (stream)
            (void)hipStreamSynchronize(stream);
    }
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
    std::unique_ptr<vision::Encoder> vision_;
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

    const LoraAdapter *lora_ = nullptr;
    const float *lora_o_a0_ = nullptr;
    std::string lora_sha256_;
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

    struct DecodeGraphKey {
        KvMode kv_mode;
        AttentionSplits splits;
        bool fused_greedy;
        bool greedy;
        int top_k;
        float temp;
        float top_p;
        const LoraAdapter *lora;
        const float *lora_o_a0;
        std::string lora_sha256;
        float lora_scale;
        bool operator==(const DecodeGraphKey &) const = default;
    };
    struct SlotState {
        explicit SlotState(Plan plan) : prefix(plan) {}
        PrefixState prefix;
        AutoCalibration calibration;
        uint64_t rng_seed = 906;
        bool rng_initialized = false;
        HipGraphSlot decode_graph;
        std::optional<DecodeGraphKey> graph_key;
    };
    // Slots stay at stable addresses for the lifetime of speculative schedulers.
    std::vector<std::unique_ptr<SlotState>> slots_;
    int active_slot_ = 0;
    SlotState &slot_state() const { return *slots_[size_t(active_slot_)]; }
    void *kv_base() const { return d_kv_.as<char>() + ws_.slot_offset(active_slot_); }
    template <class T> T *slot_scalar(size_t offset) const {
        return scratch_ptr<T>(offset) + active_slot_;
    }
    bool hip_graph_enabled_ = true;
    bool hip_graph_failed_ = false;
    int graph_captures_ = 0;
    int graph_replays_ = 0;
    int last_decode_launches_ = 0;

    void invalidate_graph() {
        slot_state().decode_graph.reset();
        slot_state().graph_key.reset();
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

    struct ScratchViews {
        int32_t *ids;
        int32_t *decode_pos;
        int32_t *decode_tok;
        const double *rope_freq;
        float *x;
        float *norm;
        int8_t *a8;
        int32_t *sums;
        float *sx;
        float *qkvg;
        float *q;
        float *attn_out;
        float *pm;
        float *pl;
        float *po;
        float *o_out;
        float *gate_up;
        float *swiglu;
        float *swiglu_peaks;
        float *down;
        float *logits;
        int32_t *out_id;
        uint64_t *rng_state;
    };

    ScratchViews scratch_views() const {
        return ScratchViews{
            .ids = scratch_ptr<int32_t>(ws_.off_ids),
            .decode_pos = slot_scalar<int32_t>(ws_.off_decode_pos),
            .decode_tok = slot_scalar<int32_t>(ws_.off_decode_tok),
            .rope_freq = scratch_ptr<double>(ws_.off_rope_freq),
            .x = scratch_ptr<float>(ws_.off_x),
            .norm = scratch_ptr<float>(ws_.off_norm_out),
            .a8 = scratch_ptr<int8_t>(ws_.off_a8_codes),
            .sums = scratch_ptr<int32_t>(ws_.off_a8_sums),
            .sx = scratch_ptr<float>(ws_.off_a8_sx),
            .qkvg = scratch_ptr<float>(ws_.off_qkvg),
            .q = scratch_ptr<float>(ws_.off_q),
            .attn_out = scratch_ptr<float>(ws_.off_attn_out),
            .pm = scratch_ptr<float>(ws_.off_splitk_m),
            .pl = scratch_ptr<float>(ws_.off_splitk_l),
            .po = scratch_ptr<float>(ws_.off_splitk_o),
            .o_out = scratch_ptr<float>(ws_.off_o_out),
            .gate_up = scratch_ptr<float>(ws_.off_gate_up),
            .swiglu = scratch_ptr<float>(ws_.off_swiglu),
            .swiglu_peaks = scratch_ptr<float>(ws_.off_swiglu_peaks),
            .down = scratch_ptr<float>(ws_.off_down),
            .logits = scratch_ptr<float>(ws_.off_logits),
            .out_id = slot_scalar<int32_t>(ws_.off_out_id),
            .rng_state = slot_scalar<uint64_t>(ws_.off_rng_state),
        };
    }

    __half *kv_ptr(int layer, bool is_v) const {
        bool local = (layer % 4) != 3;
        size_t base = 0;
        if (local) {
            int local_idx = layer - (layer / 4);
            base = size_t(local_idx * 2 + (is_v ? 1 : 0)) * ws_.kv_local_per_layer_kv_bytes;
        } else {
            int global_idx = layer / 4;
            base = ws_.slot_local_bytes() +
                   size_t(global_idx * 2 + (is_v ? 1 : 0)) * ws_.kv_global_per_layer_kv_bytes;
        }
        return reinterpret_cast<__half *>(static_cast<char *>(kv_base()) + base);
    }

    KvQ4Group *kv_global_q4_ptr(int layer, bool is_v) const {
        int global_idx = layer / 4;
        size_t base = ws_.slot_local_bytes() +
                      size_t(global_idx * 2 + (is_v ? 1 : 0)) * ws_.kv_global_per_layer_kv_bytes;
        return reinterpret_cast<KvQ4Group *>(static_cast<char *>(kv_base()) + base);
    }

    void project(const uint32_t *codes, const Params *params, const uint32_t *a,
                 unsigned stride_a_words, const int32_t *sums, unsigned stride_sums,
                 const float *sx, unsigned m, unsigned n, unsigned k, float *out,
                 unsigned stride_out) {
        launch_projection<kProjectionRows>(stream_.handle, codes, params, a, stride_a_words, sums,
                                           stride_sums, sx, m, n, k, out, stride_out);
    }

    AttentionPolicy attention_policy() const {
        return {adaptive_split_k_,
                kv_mode_ == KvMode::GlobalQ4,
                inv_shift_,
                inv_compact_,
                qk_int8_,
                lora_ != nullptr,
                sparse_ != nullptr,
                sparse_ ? sparse_->config : SparseConfig{}};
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
                        launch_fa2_inv(stream_.handle, q, k, v, pm, pl, po, pos, device_pos, m, slots,
                                       splits, seg_keys);
                        return;
                    }
                }
                launch_wave_attention_verify(stream_.handle, q, k, v, pm, pl, po, pos, m, slots,
                                             local, splits, device_pos);
                return;
            }
            if (verify) {
                hipLaunchKernelGGL(ordered_attention<KV>, dim3(kNumQHeads, m, splits),
                                   kOrderedThreads<KV>, 0, stream_.handle, q, k, v,
                                   splits == 1 ? qkvg : nullptr, out, pm, pl, po,
                                   pos, device_pos, slots, local, splits);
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
        return select_attention_reducer(true, splits, true, lora_ != nullptr) ==
               AttentionReducerKind::FusedA8;
    }

    void reduce_decode_attention(int splits, const float *pm, const float *pl, const float *po,
                                 const float *qkvg, float *out) {
        launch_attention_reduce(stream_.handle,
                                select_attention_reducer(true, splits, false, lora_ != nullptr),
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
        return resolve_attention_splits(pos, m, attention_policy());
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
        if (!slot_state().rng_initialized || slot_state().rng_seed != s) {
            slot_state().rng_seed = s;
            slot_state().rng_initialized = true;
            HIP(hipMemcpyAsync(slot_scalar<uint64_t>(ws_.off_rng_state), &slot_state().rng_seed,
                               sizeof(uint64_t), hipMemcpyHostToDevice, stream_.handle));
        }
    }

public:
    void load_vision(const std::string &path, bool a8) {
        vision_ = std::make_unique<vision::Encoder>(path, stream_.handle, a8, adaptive_split_k_);
    }
    void prepare_vision(std::span<const int> ids, const std::vector<uint8_t> &rgb) {
        if (!vision_) throw std::invalid_argument("missing --vision");
        vision_->prepare(ids, rgb);
    }
    void clear_vision() { if (vision_) vision_->clear(); }

    void set_attention_inv_shift(int shift, bool compact = false) {
        if (compact && (!adaptive_split_k_ || kv_mode_ != KvMode::GlobalQ4))
            throw std::invalid_argument("--inv-compact requires --adaptive-split-k and Q4 KV");
        set_inv_shift(shift);
        inv_compact_ = compact;
    }
    // Opt-in: Global Q4 prefill scores with int8 Q and sdot4 (approximate, needs --adaptive-split-k).
    void set_qk_int8(bool on) {
        if (on && !adaptive_split_k_)
            throw std::invalid_argument("--qk-int8 requires --adaptive-split-k");
        qk_int8_ = on;
    }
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
        // Estimate SparseScratch VRAM footprint (scores + lists + summaries + qmat).
        const size_t est_bytes = align_up(SparseScratch::estimated_bytes(WorkspacePlan::kGlobalLayers), 256);
        size_t free_now = 0, total_now = 0;
        HIP(hipMemGetInfo(&free_now, &total_now));
        if (free_now < checked_add(est_bytes, ws_.headroom_bytes))
            throw std::runtime_error("insufficient VRAM headroom for sparse prefill scratch");
        sparse_ = std::make_unique<SparseScratch>(topk, plan_.capacity, plan_.chunk, rows,
                                                   WorkspacePlan::kGlobalLayers, adaptive, dense_mask);
        ws_.extra_vram.sparse_bytes = est_bytes;
        ws_.extra_vram_bytes = ws_.extra_vram.total();
    }
    MuseEngine(const std::string &mi50_path, int capacity, int chunk,
               bool verify_tensor_sha = false, KvMode kv_mode = KvMode::GlobalQ4,
               bool adaptive_split_k = false, bool direct_io = false,
               size_t kv_cache_vram_bytes = 0,
               ExtraVramBudget extra_budget = {}, int batch_slots = 1)
        : plan_(capacity, chunk), kv_mode_(kv_mode), adaptive_split_k_(adaptive_split_k) {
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
        ExtraVramBudget budget = extra_budget;
        budget.staging_bytes = std::max<size_t>(budget.staging_bytes, size_t(64) << 20);
        ws_ = WorkspacePlan::create_serve(plan_, total_w, kv_mode_, 256ULL << 20, batch_slots,
                                    kv_cache_vram_bytes, budget);
        ws_.check_vram(free_vram);
        for (int i = 0; i < batch_slots; ++i)
            slots_.push_back(std::make_unique<SlotState>(plan_));

        d_weights_.allocate(align_up(w_cursor, 256));
        d_norms_.allocate(align_up(n_cursor, 256));
        d_kv_.allocate(ws_.kv_total_bytes);
        if (ws_.kv_cache_vram_bytes > 0)
            d_vram_cache_.allocate(ws_.kv_cache_vram_bytes);
        d_scratch_.allocate(ws_.scratch_bytes);
        d_sample_vals_.allocate((vocab + kFullVocabBlocks) * sizeof(float));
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
        auto norm_fd = cnt.open_verified_fd();
        for (const auto &ni : norm_items) {
            cnt.read_tensor_fd(norm_fd.fd, *ni.entry, bf16_buf.data(), verify_tensor_sha);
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
            StreamSyncGuard sync_guard{stream_.handle};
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
    int prefix_position() const { return slot_state().prefix.position(); }

    void set_hip_graph(bool enabled) {
        if (hip_graph_enabled_ != enabled) {
            hip_graph_enabled_ = enabled;
            invalidate_graph();
        }
    }

    void set_lora(const LoraAdapter *adapter, float strength = 1.0f) {
        const LoraAdapter *next_lora = nullptr;
        std::string next_sha;
        float next_strength = 0.0f;
        float next_scale = 0.0f;
        if (adapter != nullptr) {
            next_scale = lora_effective_scale(adapter->alpha(), adapter->rank(), strength);
            if (next_scale != 0.0f) {
                next_lora = adapter;
                next_sha = adapter->sha256();
                next_strength = strength;
                if (!d_lora_low_.ptr) {
                    size_t elems = std::max<size_t>(size_t(plan_.chunk) * 8u,
                                                    DFlashDrafter::kMaxBlock * slots_.size() * 64u * 8u);
                    d_lora_low_.allocate(elems * sizeof(float));
                }
            }
        }
        const float *next_o_a0 = next_lora ? next_lora->o_a(0) : nullptr;
        if (lora_ != next_lora || lora_o_a0_ != next_o_a0 || lora_sha256_ != next_sha ||
            lora_scale_ != next_scale)
            invalidate_graph();
        lora_ = next_lora;
        lora_o_a0_ = next_o_a0;
        lora_sha256_ = std::move(next_sha);
        lora_strength_ = next_strength;
        lora_scale_ = next_scale;
    }

    void launch_lora_proj(const float *x, const float *a, const float *b_t, float *out,
                          unsigned m, unsigned n, unsigned k, bool verify = false) {
        float *d_low = d_lora_low_.as<float>();
        // Verify each proposal with the same FP32 reduction order as M=1 decode.
        if ((m <= 4u || (verify && m <= DFlashDrafter::kMaxBlock * slots_.size())) &&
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
    ~MuseEngine() {
        if (stream_.handle)
            (void)hipStreamSynchronize(stream_.handle);
        invalidate_graph();
    }

    void reset() {
        if (sparse_)
            sparse_->truncate(0);
        slot_state().prefix.reset();
        slot_state().rng_initialized = false;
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
    // Each continuation owns its proposal until rollback, including across a
    // blocked client ACK. The layer arena is shared only during a forward.
    struct VerifyStorage {
        float logits[16 * vocab];
        uint16_t draft_hidden[15 * DFlashDrafter::kHidden];
        uint16_t taps[16 * DFlashDrafter::kTapHidden];
        uint32_t backup[WorkspacePlan::kLocalLayers * 2 * 16 * 128];
        int32_t ids[16], predictions[16];
    };
    static_assert(sizeof(VerifyStorage) <= WorkspacePlan::kVerifySlotBytes);
    struct Segment {
        int slot, pos, rows;
        uint16_t *tap_dst;
        bool greedy;
        bool done = false;
        int width = 0;
        std::exception_ptr error;
        bool replayed = false;
        DFlashDrafter *drafter = nullptr;
        DFlashDrafter::Head *head = nullptr;
    };
    struct PackedKey {
        struct Part {
            int slot, rows;
            AttentionSplits splits;
            bool operator==(const Part &) const = default;
        };
        std::array<Part, 3> parts{};
        bool fused;
        bool adaptive;
        const LoraAdapter *adapter;
        std::string sha;
        float scale;
        bool operator==(const PackedKey &) const = default;
    };
    struct PackedGraph {
        HipGraphSlot graph;
        std::optional<PackedKey> key;
        int hits = 0;
    };
    std::array<PackedGraph, 2> packed_graphs_;
    bool packed_graph_failed_ = false;
    Buffer batch_storage_;
    std::vector<Segment *> pending_;
    VerifyStorage *storage(int slot) { return batch_storage_.as<VerifyStorage>() + slot; }
    void prepare_batch() {
        ensure_dflash_buffers();
        batch_storage_.allocate(sizeof(VerifyStorage) * slots_.size());
        pending_.reserve(slots_.size());
    }

    void copy_device(void *dst, const void *src, size_t bytes) {
        HIP(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream_.handle));
    }

    // Use the same rendezvous for the assistant head and target verify.
    // A second rotation here would fragment a full three-slot batch.
    void finish_heads() {
        std::array<DFlashDrafter::Head *, 3> heads{};
        size_t count = 0;
        DFlashDrafter *draft = nullptr;
        for (auto *segment : pending_) {
            if (!segment->head) continue;
            draft = segment->drafter;
            heads[count++] = segment->head;
        }
        if (draft) draft->project_heads(stream_.handle, std::span(heads).first(count));
    }

    // One bounded graph per width. Never capture a block that crosses an
    // attention split boundary: its row offsets depend on absolute position.
    bool run_packed(int count, int32_t *predictions) {
        auto enqueue = [&](bool dynamic_pos) {
            forward_chunk(0, {}, true, nullptr, d_dflash_taps_.as<uint16_t>(),
                          predictions, true, count, "verify", true, true, pending_, dynamic_pos);
        };
        auto eager = [&] { enqueue(false); return false; };
        if (pending_.size() < 2 || !hip_graph_enabled_ || hip_graph_failed_ ||
            packed_graph_failed_ || InferenceTrace::current)
            return eager();
        PackedKey key{{}, predictions != nullptr, adaptive_split_k_, lora_, lora_sha256_, lora_scale_};
        for (size_t i = 0; i < pending_.size(); ++i) {
            auto &job = *pending_[i];
            auto splits = splits_for(job.pos);
            if (splits != splits_for(job.pos + job.rows - 1)) return eager();
            key.parts[i] = {job.slot, job.rows, splits};
        }
        auto &entry = packed_graphs_[pending_.size() - 2];
        if (entry.key != key) {
            entry.key = std::move(key);
            entry.hits = 0;
            return eager();
        }
        if (++entry.hits < 3) return eager();
        for (const auto *job : pending_) {
            auto *position = scratch_ptr<int32_t>(ws_.off_decode_pos) + job->slot;
            HIP(hipMemcpyAsync(position, &job->pos, sizeof(int32_t), hipMemcpyHostToDevice,
                               stream_.handle));
        }
        if ((entry.hits == 3 && !entry.graph.capture(stream_.handle, [&] { enqueue(true); })) ||
            !entry.graph.launch(stream_.handle)) {
            packed_graph_failed_ = true;
            return eager();
        }
        return true;
    }

    // One ticket rotation lets the other runnable slots submit their rows.
    // The first continuation back executes all pending rows in a single pass.
    void batch_forward(int pos, int rows, const int *host_ids, uint16_t *taps,
                       bool raw, bool greedy = false, DFlashDrafter *draft = nullptr,
                       DFlashDrafter::Head *head = nullptr) {
        auto &turn = *ServeTurn::current;
        Segment job{current_slot(), pos, rows, taps, greedy, false, 0, {}, false, draft, head};
        auto sv = scratch_views();
        // With a single active request no other slot can have pending rows.
        // Keep the ticket and consume logits in place before the next yield.
        if (!head && turn.active->load() == 1 && pending_.empty()) {
            if (host_ids)
                HIP(hipMemcpyAsync(sv.ids, host_ids, rows * sizeof(int32_t),
                                   hipMemcpyHostToDevice, stream_.handle));
            Segment *single[] = {&job};
            forward_chunk(0, {}, true, nullptr, taps,
                          greedy ? d_dflash_batch_preds_.as<int32_t>() : nullptr,
                          true, rows, "verify", true, raw, single);
            turn.record_target_pass(1);
            return;
        }
        auto *saved = storage(job.slot);
        if (host_ids)
            HIP(hipMemcpyAsync(saved->ids, host_ids, rows * sizeof(int32_t),
                               hipMemcpyHostToDevice, stream_.handle));
        else if (!head) {
            copy_device(saved->ids, sv.ids, rows * sizeof(int32_t));
        }
        pending_.push_back(&job);
        try {
            turn.rotate();
        } catch (...) {
            std::erase(pending_, &job);
            throw;
        }
        if (!job.done) {
            try {
                std::sort(pending_.begin(), pending_.end(),
                          [](auto *a, auto *b) { return a->slot < b->slot; });
                finish_heads();
                int count = 0;
                for (auto *s : pending_) {
                    copy_device(sv.ids + count, storage(s->slot)->ids, s->rows * sizeof(int32_t));
                    count += s->rows;
                }
                const bool fused = count <= DFlashDrafter::kMaxBlock &&
                    std::all_of(pending_.begin(), pending_.end(), [](auto *s) { return s->greedy; });
                auto *predictions = d_dflash_batch_preds_.as<int32_t>();
                const bool replayed = run_packed(count, fused ? predictions : nullptr);
                int first = 0;
                for (auto *s : pending_) {
                    s->replayed = replayed;
                    auto *dst = storage(s->slot);
                    if (fused) {
                        copy_device(dst->predictions, predictions + first, s->rows * sizeof(int32_t));
                    } else if (s->greedy) {
                        // Mixed sampler batches share raw logits. Only greedy rows run argmax.
                        const int n = (vocab + 255) / 256;
                        for (int row = 0; row < s->rows; ++row) {
                            hipLaunchKernelGGL(logits_argmax_stage1, dim3(n), dim3(256), 0,
                                stream_.handle, sv.logits + size_t(first + row) * vocab,
                                vocab, d_sample_vals_.as<float>(), d_sample_ids_.as<int32_t>());
                            hipLaunchKernelGGL(greedy_stage2, dim3(1), dim3(256), 0, stream_.handle,
                                d_sample_vals_.as<float>(), d_sample_ids_.as<int32_t>(), n,
                                dst->predictions + row, nullptr);
                        }
                    } else {
                        copy_device(dst->logits, sv.logits + size_t(first) * vocab,
                                    size_t(s->rows) * vocab * sizeof(float));
                    }
                    if (s->tap_dst)
                        copy_device(s->tap_dst, d_dflash_taps_.as<uint16_t>() +
                                    size_t(first) * DFlashDrafter::kTapHidden,
                                    size_t(s->rows) * DFlashDrafter::kTapHidden * sizeof(uint16_t));
                    first += s->rows;
                }
            } catch (...) {
                for (auto *s : pending_) s->error = std::current_exception();
            }
            for (auto *s : pending_) {
                s->done = true;
                s->width = int(pending_.size());
            }
            pending_.clear();
        }
        if (job.error) std::rethrow_exception(job.error);
        turn.record_target_pass(job.width);
        if (job.replayed) ++turn.target_graph_replays;
        if (head && head->packed) ++turn.packed_draft_heads;
        if (greedy) {
            copy_device(d_dflash_batch_preds_.ptr, saved->predictions, rows * sizeof(int32_t));
            return;
        }
        copy_device(sv.logits, saved->logits, size_t(rows) * vocab * sizeof(float));
        if (!raw) {
            size_t n = size_t(rows) * vocab;
            hipLaunchKernelGGL(apply_softcap, dim3((n + 255) / 256), dim3(256), 0, stream_.handle,
                               sv.logits, n);
        }
    }

    bool forward_chunk(int pos, std::span<const int> ids, bool all_logits = false,
                       TraceData *trace = nullptr, uint16_t *d_taps_out = nullptr,
                       int32_t *d_verify_preds_out = nullptr, bool ids_on_device = false,
                       int device_m = 0, const char *phase = "prefill", bool verify = false,
                       bool defer_softcap = false, std::span<Segment *> segments = {},
                       bool dynamic_pos = false) {
        const auto sv = scratch_views();
        int32_t *d_ids = sv.ids;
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

        float *d_x = sv.x;
        float *d_norm = sv.norm;
        int8_t *d_a8 = sv.a8;
        int32_t *d_sums = sv.sums;
        float *d_sx = sv.sx;

        float *d_qkvg = sv.qkvg;
        float *d_q = sv.q;
        float *d_attn_out = sv.attn_out;
        float *d_pm = sv.pm;
        float *d_pl = sv.pl;
        float *d_po = sv.po;
        float *d_o_out = sv.o_out;

        float *d_gate_up = sv.gate_up;
        float *d_swiglu = sv.swiglu;
        float *d_swiglu_peaks = sv.swiglu_peaks;
        float *d_down = sv.down;
        float *d_logits = sv.logits;
        const double *d_rope_freq = sv.rope_freq;

        // 1. Embedding lookup (+ optional embed LoRA) + unweighted RMSNorm (eps=1e-5)
        if (lora_ != nullptr && lora_->has_embed()) {
            hipLaunchKernelGGL(embed_lookup_lora_norm, dim3(m), dim3(256), 0, stream_.handle,
                               embed_codes_, embed_meta_, d_ids, lora_->embed_a(),
                               lora_->embed_b_t(), lora_->rank(), lora_scale_, m,
                               int(WorkspacePlan::kHidden), vocab, d_x);
        } else {
            hipLaunchKernelGGL(embed_lookup_norm, dim3(m), dim3(256), 0, stream_.handle,
                               embed_codes_, embed_meta_, d_ids, m, int(WorkspacePlan::kHidden),
                               d_x);
        }

        if (vision_ && segments.empty()) vision_->apply(pos, m, d_x);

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

        bool use_fused = (trace == nullptr);
        if (use_fused) {
            hipLaunchKernelGGL(batched_rmsnorm_a8, dim3(m), dim3(256), 0, stream_.handle, d_x,
                               layers_[0].in_norm, m, int(WorkspacePlan::kHidden), 1e-5f, true,
                               d_norm, d_sx, d_a8, d_sums);
        }

        if (sparse_)
            sparse_->truncate(pos);

        LayerTrace timing(stream_.handle, verify ? "verify" : phase, pos, m, WorkspacePlan::kLayers);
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
            const auto attn_policy = attention_policy();
            bool global_q4 = (!local && kv_mode_ == KvMode::GlobalQ4);
            // All projections share the packed rows. RoPE and attention see
            // only one contiguous sequence and its own ring/absolute position.
            auto attend_segment = [&](int pos, int m, int first_row, int slot) {
                auto delta = (ptrdiff_t(slot) - current_slot()) * ptrdiff_t(ws_.slot_kv_bytes() / sizeof(__half));
                auto *k_cache = kv_ptr(i, false) + delta;
                auto *v_cache = kv_ptr(i, true) + delta;
                auto *d_qkvg = sv.qkvg + first_row * kQkvgCols;
                auto *d_q = sv.q + first_row * kNumQHeads * kHeadDim;
                auto *d_attn_out = sv.attn_out + first_row * kNumQHeads * kHeadDim;
                const auto *position = dynamic_pos ? scratch_ptr<int32_t>(ws_.off_decode_pos) + slot : nullptr;
                auto attend_chunk = [&](auto *keys, auto *values) {
                    for (int first = 0; first < m;) {
                        const auto step =
                            next_attention_step(pos, m, first, local, verify, i / 4, attn_policy);
                        if constexpr (std::is_same_v<std::remove_cv_t<std::remove_pointer_t<decltype(keys)>>,
                                                     KvQ4Group>) {
                            if (step.kernel == AttentionKernelKind::SparseFa2) {
                                sparse_->select(stream_.handle, keys, d_q, pos, m, i / 4);
                                sparse_->attend(stream_.handle, keys, values, d_q, d_qkvg, d_attn_out,
                                                d_pm, d_pl, d_po, pos, plan_.capacity, m, qk_int8_);
                                launch_attention_reduce(stream_.handle, step.reducer, d_pm, d_pl, d_po,
                                                        d_qkvg, d_attn_out, m, step.splits);
                                return;
                            }
                        }
                        auto *gate = d_qkvg + step.offset * kQkvgCols;
                        auto *out = d_attn_out + step.offset * kNumQHeads * kHeadDim;
                        // FA2 changes the reduction order and can flip greedy argmax.
                        // All draft sources must use the same partitions as M=1.
                        attend(d_q + step.offset * kNumQHeads * kHeadDim, keys, values, gate, out,
                               d_pm, d_pl, d_po, pos + step.offset, step.rows, position, slots, local,
                               step.splits, step.fast_prefill, verify, step.seg_keys);
                        if (step.splits > 1) {
                            launch_attention_reduce(stream_.handle, AttentionReducerKind::Short, d_pm,
                                                    d_pl, d_po, gate, out, step.rows, step.splits);
                        }
                        first += step.rows;
                    }
                };
                if (global_q4) {
                    KvQ4Group *k_q4 = reinterpret_cast<KvQ4Group *>(k_cache);
                    KvQ4Group *v_q4 = reinterpret_cast<KvQ4Group *>(v_cache);
                    if (dynamic_pos) {
                        hipLaunchKernelGGL(qkv_norm_kv_write_global_q4_devpos, dim3(36, m), dim3(64), 0,
                                           stream_.handle, d_qkvg, d_q, k_q4, v_q4, position);
                    } else {
                        hipLaunchKernelGGL(qkv_norm_kv_write_global_q4, dim3(36, m), dim3(64), 0,
                                           stream_.handle, d_qkvg, d_q, k_q4, v_q4, pos, m);
                    }
                    attend_chunk(k_q4, v_q4);
                    if (pos == sparse_audit_pos_ && !verify && m == 512)
                        audit_sparse_layer(stream_.handle, i, pos, m, plan_.capacity, k_q4, v_q4,
                                           d_q, d_qkvg, d_attn_out, d_pm, d_pl, d_po, copy_vec);
                } else {
                    if (dynamic_pos) {
                        hipLaunchKernelGGL(qkv_norm_rope_kv_write_devpos, dim3(36, m), dim3(64), 0,
                                           stream_.handle, d_qkvg, d_q, k_cache, v_cache, position, d_rope_freq, slots, local);
                    } else {
                        hipLaunchKernelGGL(qkv_norm_rope_kv_write, dim3(36, m), dim3(64), 0, stream_.handle,
                                           d_qkvg, d_q, k_cache, v_cache, pos, m, slots, local,
                                           d_rope_freq);
                    }
                    attend_chunk(k_cache, v_cache);
                }

            };
            if (segments.empty()) {
                attend_segment(pos, m, 0, current_slot());
            } else {
                int first = 0;
                for (auto *segment : segments) {
                    attend_segment(segment->pos, segment->rows, first, segment->slot);
                    first += segment->rows;
                }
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

            if (fuse_gate_up_ && m % 64 == 0 && !verify) {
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
                launch_swiglu_a8_policy(stream_.handle, d_gate_up, m, int(WorkspacePlan::kFfnHidden),
                                        use_fused, d_swiglu, d_swiglu_peaks, d_sx, d_a8, d_sums);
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
            timing.completed(i);
        }
        timing.finish();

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
        // Sampled verification consumes raw logits only in the fused Top-K pass.
        if (defer_softcap)
            return false;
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

    // Offline teacher forcing: compare M=1 decode with the sampled verify schedule
    // in [prefix_len, ids.size()) to a raw FP32 binary file. Returns per-step argmax IDs.
    std::vector<int> dump_decode_logits(std::span<const int> ids, int prefix_len,
                                        const std::string &out_bin_path, int block = 1) {
        if ((block != 1 && block != 4 && block != 8 && block != 16) || block > plan_.chunk)
            throw std::invalid_argument("expected eval block 1, 4, 8 or 16 within chunk");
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
        std::vector<float> host_logits(size_t(block) * vocab);
        std::vector<int> top1_ids;
        top1_ids.reserve(ids.size() - size_t(prefix_len));
        for (size_t pos = size_t(prefix_len); pos < ids.size(); pos += block) {
            size_t rows = std::min(size_t(block), ids.size() - pos);
            forward_chunk(int(pos), ids.subspan(pos, rows), true, nullptr, nullptr, nullptr,
                          false, 0, "decode", block > 1);
            size_t bytes = rows * vocab * sizeof(float);
            HIP(hipMemcpyAsync(host_logits.data(), scratch_ptr<float>(ws_.off_logits),
                               bytes, hipMemcpyDeviceToHost, stream_.handle));
            HIP(hipStreamSynchronize(stream_.handle));
            out.write(reinterpret_cast<const char *>(host_logits.data()), std::streamsize(bytes));
            if (!out)
                throw std::runtime_error("failed writing logits output: " + out_bin_path);
            for (size_t r = 0; r < rows; ++r) {
                auto first = host_logits.begin() + r * vocab;
                top1_ids.push_back(int(std::max_element(first, first + vocab) - first));
            }
        }
        return top1_ids;
    }

    // Sample 1 token from the last computed logits in `d_logits`. Only 4 bytes D2H in greedy and
    // GPU top-k (k <= 64) modes!
    int sample_token(const SamplerConfig &cfg, int logit_row_idx = 0) {
        const float *d_logits = scratch_ptr<float>(ws_.off_logits) + size_t(logit_row_idx) * vocab;
        int32_t *d_out_id = slot_scalar<int32_t>(ws_.off_out_id);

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

        if (cfg.top_k == 0) {
            sync_rng(cfg.seed);
            hipLaunchKernelGGL(full_vocab_max_stage1, dim3(kFullVocabBlocks), dim3(256), 0,
                               stream_.handle, d_logits, vocab, d_sample_vals_.as<float>(),
                               d_sample_ids_.as<int32_t>());
            hipLaunchKernelGGL(full_vocab_weights, dim3(kFullVocabBlocks), dim3(256), 0,
                               stream_.handle, d_logits, vocab, cfg.temperature,
                               d_sample_vals_.as<float>(), d_sample_vals_.as<float>() + kFullVocabBlocks);
            hipLaunchKernelGGL(full_vocab_pick_stage2, dim3(1), dim3(256), 0, stream_.handle,
                               d_logits, vocab, cfg.top_p,
                               d_sample_vals_.as<float>() + kFullVocabBlocks,
                               slot_scalar<uint64_t>(ws_.off_rng_state), d_out_id);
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
                               slot_scalar<uint64_t>(ws_.off_rng_state), d_out_id);
            int32_t tok = -1;
            HIP(hipMemcpyAsync(&tok, d_out_id, sizeof(int32_t), hipMemcpyDeviceToHost,
                               stream_.handle));
            HIP(hipStreamSynchronize(stream_.handle));
            return tok;
        }

        // Fallback for top_k > 64: sanitize non-finite logits before partial_sort.
        sync_rng(cfg.seed);
        uint64_t state;
        HIP(hipMemcpyAsync(&state, slot_scalar<uint64_t>(ws_.off_rng_state), sizeof(state),
                           hipMemcpyDeviceToHost, stream_.handle));
        std::vector<float> logits(vocab);
        HIP(hipMemcpyAsync(logits.data(), d_logits, size_t(vocab) * sizeof(float),
                           hipMemcpyDeviceToHost, stream_.handle));
        HIP(hipStreamSynchronize(stream_.handle));
        for (float &v : logits)
            if (!std::isfinite(v))
                v = -INFINITY;
        std::vector<int32_t> idx(vocab);
        for (int i = 0; i < vocab; ++i)
            idx[i] = i;
        int k_limit = (cfg.top_k > 0 && cfg.top_k < vocab) ? cfg.top_k : vocab;
        std::partial_sort(idx.begin(), idx.begin() + k_limit, idx.end(), [&](int a, int b) {
            return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
        });
        float max_v = logits[idx[0]];
        if (!std::isfinite(max_v))
            return 0;
        std::vector<double> probs(k_limit);
        double sum_e = 0.0;
        for (int i = 0; i < k_limit; ++i) {
            double p = std::isfinite(logits[idx[i]])
                           ? std::exp(double(logits[idx[i]] - max_v) / double(cfg.temperature))
                           : 0.0;
            probs[i] = p;
            sum_e += p;
        }
        double inv = (sum_e > 0.0) ? (1.0 / sum_e) : 1.0;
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
        HIP(hipMemcpyAsync(slot_scalar<uint64_t>(ws_.off_rng_state), &state, sizeof(state),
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
        return idx[keep - 1];
    }

    enum class DecodeOp {
        Embed,
        InNorm,
        Qkvg,
        QkvRope,
        Attn,
        Splitk,
        A8,
        OProj,
        PostAttn,
        GateUp,
        Swiglu,
        Down,
        PostFfn,
        LmHead,
        Epilogue
    };

    template <typename OpRunner>
    void run_decode_layer(int i, AttentionSplits splits, const ScratchViews &sv,
                          OpRunner &&run) const {
        auto *self = const_cast<MuseEngine *>(this);
        const auto &lw = layers_[size_t(i)];
        const bool local = (i % 4) != 3;
        const int slots = local ? plan_.ring : plan_.capacity;
        const int layer_splits = local ? splits.local : splits.global;
        const int layer_seg = local ? 0 : splits.global_seg;
        __half *k_cache = self->kv_ptr(i, false);
        __half *v_cache = self->kv_ptr(i, true);

        if (i == 0) {
            run(DecodeOp::InNorm, 1, [&] {
                hipLaunchKernelGGL(batched_rmsnorm_a8, dim3(1), dim3(256), 0, stream_.handle, sv.x,
                                   lw.in_norm, 1, int(WorkspacePlan::kHidden), 1e-5f, true, sv.norm,
                                   sv.sx, sv.a8, sv.sums);
            });
        }
        run(DecodeOp::Qkvg, 1, [&] {
            self->project(lw.qkvg_codes, lw.qkvg_meta, reinterpret_cast<const uint32_t *>(sv.a8),
                          WorkspacePlan::kHidden / 4, sv.sums, WorkspacePlan::kHidden / 256, sv.sx,
                          1, 8704, WorkspacePlan::kHidden, sv.qkvg, 8704);
        });
        if (!local && kv_mode_ == KvMode::GlobalQ4) {
            KvQ4Group *k_q4 = self->kv_global_q4_ptr(i, false);
            KvQ4Group *v_q4 = self->kv_global_q4_ptr(i, true);
            run(DecodeOp::QkvRope, 1, [&] {
                hipLaunchKernelGGL(qkv_norm_kv_write_global_q4_devpos, dim3(36, 1), dim3(64), 0,
                                   stream_.handle, sv.qkvg, sv.q, k_q4, v_q4, sv.decode_pos);
            });
            run(DecodeOp::Attn, 1, [&] {
                self->attend(sv.q, k_q4, v_q4, sv.qkvg, sv.attn_out, sv.pm, sv.pl, sv.po, 0, 1,
                             sv.decode_pos, slots, local, layer_splits, false, false, layer_seg);
            });
        } else {
            run(DecodeOp::QkvRope, 1, [&] {
                hipLaunchKernelGGL(qkv_norm_rope_kv_write_devpos, dim3(36, 1), dim3(64), 0,
                                   stream_.handle, sv.qkvg, sv.q, k_cache, v_cache, sv.decode_pos,
                                   sv.rope_freq, slots, local);
            });
            run(DecodeOp::Attn, 1, [&] {
                self->attend(sv.q, k_cache, v_cache, sv.qkvg, sv.attn_out, sv.pm, sv.pl, sv.po, 0,
                             1, sv.decode_pos, slots, local, layer_splits);
            });
        }
        if (fuse_decode_attention(layer_splits)) {
            run(DecodeOp::Splitk, 1, [&] {
                self->finish_decode_attention(layer_splits, sv.pm, sv.pl, sv.po, sv.qkvg,
                                              sv.attn_out, sv.sx, sv.a8, sv.sums);
            });
        } else {
            if (layer_splits > 1) {
                run(DecodeOp::Splitk, 1, [&] {
                    self->reduce_decode_attention(layer_splits, sv.pm, sv.pl, sv.po, sv.qkvg,
                                                  sv.attn_out);
                });
            }
            run(DecodeOp::A8, 1, [&] {
                hipLaunchKernelGGL(attention_a8, dim3(1), dim3(kAttentionA8Threads), 0,
                                   stream_.handle, sv.attn_out, sv.sx, sv.a8, sv.sums);
            });
        }
        run(DecodeOp::OProj, 1, [&] {
            self->project(lw.o_codes, lw.o_meta, reinterpret_cast<const uint32_t *>(sv.a8),
                          4096 / 4, sv.sums, 4096 / 256, sv.sx, 1, WorkspacePlan::kHidden, 4096,
                          sv.o_out, WorkspacePlan::kHidden);
        });
        if (lora_ != nullptr) {
            run(DecodeOp::OProj, 2, [&] {
                self->launch_lora_proj(sv.attn_out, lora_->o_a(i), lora_->o_b_t(i), sv.o_out, 1u,
                                       unsigned(WorkspacePlan::kHidden), 4096u);
            });
        }
        run(DecodeOp::PostAttn, 1, [&] {
            hipLaunchKernelGGL(batched_post_norm_res_pre_norm_a8, dim3(1), dim3(kNormThreads), 0,
                               stream_.handle, sv.o_out, lw.post_attn_norm, sv.x, lw.pre_ffn_norm,
                               1, 1e-8f, 1e-5f, true, sv.sx, sv.a8, sv.sums);
        });

        run(DecodeOp::GateUp, 1, [&] {
            self->project(lw.gate_up_codes, lw.gate_up_meta,
                          reinterpret_cast<const uint32_t *>(sv.a8), WorkspacePlan::kHidden / 4,
                          sv.sums, WorkspacePlan::kHidden / 256, sv.sx, 1,
                          WorkspacePlan::kGateUpCols, WorkspacePlan::kHidden, sv.gate_up,
                          WorkspacePlan::kGateUpCols);
        });
        run(DecodeOp::Swiglu, 2, [&] {
            launch_swiglu_a8(stream_.handle, sv.gate_up, 1, WorkspacePlan::kFfnHidden, sv.swiglu,
                             sv.swiglu_peaks, sv.sx, sv.a8, sv.sums);
        });
        run(DecodeOp::Down, 1, [&] {
            self->project(lw.down_codes, lw.down_meta, reinterpret_cast<const uint32_t *>(sv.a8),
                          WorkspacePlan::kFfnHidden / 4, sv.sums, WorkspacePlan::kFfnHidden / 256,
                          sv.sx, 1, WorkspacePlan::kHidden, WorkspacePlan::kFfnHidden, sv.down,
                          WorkspacePlan::kHidden);
        });
        if (lora_ != nullptr) {
            run(DecodeOp::Down, 2, [&] {
                self->launch_lora_proj(sv.swiglu, lora_->down_a(i), lora_->down_b_t(i), sv.down, 1u,
                                       unsigned(WorkspacePlan::kHidden),
                                       unsigned(WorkspacePlan::kFfnHidden));
            });
        }

        const float *next_w = (i + 1 < int(WorkspacePlan::kLayers))
                                  ? layers_[size_t(i + 1)].in_norm
                                  : final_norm_;
        const bool next_centered = (i + 1 < int(WorkspacePlan::kLayers));
        run(DecodeOp::PostFfn, 1, [&] {
            hipLaunchKernelGGL(batched_post_norm_res_pre_norm_a8, dim3(1), dim3(kNormThreads), 0,
                               stream_.handle, sv.down, lw.post_ffn_norm, sv.x, next_w, 1, 1e-8f,
                               1e-5f, next_centered, sv.sx, sv.a8, sv.sums);
        });
    }

    template <typename OpRunner>
    void run_decode_step(AttentionSplits splits, const SamplerConfig &sampler,
                         bool can_use_fused_greedy, OpRunner &&run, int pos = -1) const {
        const auto sv = scratch_views();
        run(DecodeOp::Embed, 1, [&] {
            if (lora_ != nullptr && lora_->has_embed()) {
                hipLaunchKernelGGL(embed_lookup_lora_norm, dim3(1), dim3(256), 0, stream_.handle,
                                   embed_codes_, embed_meta_, sv.decode_tok, lora_->embed_a(),
                                   lora_->embed_b_t(), lora_->rank(), lora_scale_, 1,
                                   int(WorkspacePlan::kHidden), vocab, sv.x);
            } else {
                hipLaunchKernelGGL(embed_lookup_norm, dim3(1), dim3(256), 0, stream_.handle,
                                   embed_codes_, embed_meta_, sv.decode_tok, 1,
                                   int(WorkspacePlan::kHidden), sv.x);
            }
        });

        // Launch counting and graph capture use pos=-1 and must not record events.
        LayerTrace timing(stream_.handle, "decode", pos, 1, WorkspacePlan::kLayers);
        for (int i = 0; i < int(WorkspacePlan::kLayers); ++i) {
            run_decode_layer(i, splits, sv, run);
            timing.completed(i);
        }
        timing.finish();

        if (can_use_fused_greedy) {
            run(DecodeOp::LmHead, 2, [&] {
                int num_blocks = (vocab + 15) / 16;
                hipLaunchKernelGGL(tiled_lm_head_greedy_stage1, dim3(num_blocks), dim3(128), 0,
                                   stream_.handle, lm_head_codes_, lm_head_meta_,
                                   reinterpret_cast<const uint32_t *>(sv.a8), sv.sums, sv.sx, vocab,
                                   d_sample_vals_.as<float>(), d_sample_ids_.as<int32_t>());
                hipLaunchKernelGGL(greedy_stage2, dim3(1), dim3(256), 0, stream_.handle,
                                   d_sample_vals_.as<float>(), d_sample_ids_.as<int32_t>(),
                                   num_blocks, sv.out_id, nullptr);
            });
        } else {
            run(DecodeOp::LmHead, sampler.top_k == 0 ? 5 : 4, [&] {
                launch_projection<kProjectionRows>(
                    stream_.handle, lm_head_codes_, lm_head_meta_,
                    reinterpret_cast<const uint32_t *>(sv.a8), WorkspacePlan::kHidden / 4, sv.sums,
                    WorkspacePlan::kHidden / 256, sv.sx, 1, vocab, WorkspacePlan::kHidden,
                    sv.logits, vocab);
                hipLaunchKernelGGL(apply_softcap, dim3((vocab + 255) / 256), dim3(256), 0,
                                   stream_.handle, sv.logits, size_t(vocab));
                if (sampler.temperature <= 0.0f || sampler.top_k == 1) {
                    int num_blocks = (vocab + 255) / 256;
                    hipLaunchKernelGGL(logits_argmax_stage1, dim3(num_blocks), dim3(256), 0,
                                       stream_.handle, sv.logits, vocab, d_sample_vals_.as<float>(),
                                       d_sample_ids_.as<int32_t>());
                    hipLaunchKernelGGL(greedy_stage2, dim3(1), dim3(256), 0, stream_.handle,
                                       d_sample_vals_.as<float>(), d_sample_ids_.as<int32_t>(),
                                       num_blocks, sv.out_id, nullptr);
                } else if (sampler.top_k == 0) {
                    hipLaunchKernelGGL(full_vocab_max_stage1, dim3(kFullVocabBlocks), dim3(256), 0,
                                       stream_.handle, sv.logits, vocab,
                                       d_sample_vals_.as<float>(), d_sample_ids_.as<int32_t>());
                    hipLaunchKernelGGL(full_vocab_weights, dim3(kFullVocabBlocks), dim3(256), 0,
                                       stream_.handle, sv.logits, vocab, sampler.temperature,
                                       d_sample_vals_.as<float>(),
                                       d_sample_vals_.as<float>() + kFullVocabBlocks);
                    hipLaunchKernelGGL(full_vocab_pick_stage2, dim3(1), dim3(256), 0,
                                       stream_.handle, sv.logits, vocab, sampler.top_p,
                                       d_sample_vals_.as<float>() + kFullVocabBlocks,
                                       sv.rng_state, sv.out_id);
                } else {
                    constexpr int kStage1Blocks = 64;
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_stage1<64>), dim3(kStage1Blocks),
                                       dim3(256), 0, stream_.handle, sv.logits, vocab,
                                       sampler.top_k, d_sample_vals_.as<float>(),
                                       d_sample_ids_.as<int32_t>());
                    hipLaunchKernelGGL(topk_topp_sample_stage2, dim3(1), dim3(256), 0,
                                       stream_.handle, d_sample_vals_.as<float>(),
                                       d_sample_ids_.as<int32_t>(), kStage1Blocks * sampler.top_k,
                                       sampler.top_k, sampler.temperature, sampler.top_p,
                                       sv.rng_state, sv.out_id);
                }
            });
        }

        run(DecodeOp::Epilogue, 1, [&] {
            hipLaunchKernelGGL(decode_step_epilogue, dim3(1), dim3(1), 0, stream_.handle,
                               sv.decode_pos, sv.decode_tok, sv.out_id, mapped_token_);
        });
    }

    // Enqueue 1 full M=1 decode step + GPU sampling + epilogue using only device-resident buffers.
    // Graph capture always uses pos=-1, excluding all tracing and host synchronization.
    void enqueue_decode_step(AttentionSplits splits, const SamplerConfig &sampler,
                             bool can_use_fused_greedy, int pos = -1) {
        int launches = 0;
        run_decode_step(splits, sampler, can_use_fused_greedy,
                        [&](DecodeOp, int count, auto &&fn) {
                            launches += count;
                            fn();
                        }, pos);
        last_decode_launches_ = launches;
    }

    int count_decode_step_launches(AttentionSplits splits, const SamplerConfig &sampler,
                                   bool can_use_fused_greedy) const {
        int launches = 0;
        run_decode_step(splits, sampler, can_use_fused_greedy,
                        [&](DecodeOp, int count, auto &&) { launches += count; });
        return launches;
    }

    bool run_decode_device_step(int pos, const SamplerConfig &sampler) {
        const auto splits = splits_for(pos);
        bool is_greedy = sampler.greedy();
        bool can_fused_greedy = is_greedy;
        DecodeGraphKey key{kv_mode_,
                           splits,
                           can_fused_greedy,
                           is_greedy,
                           is_greedy ? 0 : sampler.top_k,
                           is_greedy ? 0.0f : sampler.temperature,
                           is_greedy ? 1.0f : sampler.top_p,
                           lora_,
                           lora_o_a0_,
                           lora_sha256_,
                           lora_scale_};

        if (hip_graph_enabled_ && !hip_graph_failed_ && !InferenceTrace::current) {
            if (!slot_state().decode_graph.valid() || slot_state().graph_key != key) {
                invalidate_graph();
                if (!slot_state().decode_graph.capture(stream_.handle, [&]() {
                        enqueue_decode_step(splits, sampler, can_fused_greedy);
                    })) {
                    hip_graph_failed_ = true;
                    enqueue_decode_step(splits, sampler, can_fused_greedy);
                    return !can_fused_greedy;
                }
                slot_state().graph_key = key;
                ++graph_captures_;
            }
            if (!slot_state().decode_graph.launch(stream_.handle)) {
                invalidate_graph();
                hip_graph_failed_ = true;
                enqueue_decode_step(splits, sampler, can_fused_greedy);
                return !can_fused_greedy;
            }
            ++graph_replays_;
            return !can_fused_greedy;
        }

        enqueue_decode_step(splits, sampler, can_fused_greedy, pos);
        return !can_fused_greedy;
    }

    int current_slot() const { return active_slot_; }
    size_t slot_bytes() const { return ws_.slot_kv_bytes(); }
    size_t effective_l1_bytes() const { return ws_.kv_cache_vram_bytes; }

    // Only switch at step boundaries, after rollback and assistant commit. The
    // shared stage aliases logits with attention and FFN temporaries. Preserve
    // the one reusable logits row before the next slot writes to that stage.
    void bind_slot(int slot, KvTransfer &transfer, DFlashDrafter *draft) {
        (void)ws_.slot_offset(slot);
        static_assert(KvTransfer::kAssistantTotalBytes == WorkspacePlan::kAssistantRingBytes);
        if (slot != active_slot_) {
            auto *stage = scratch_ptr<float>(ws_.off_logits);
            auto *rows = scratch_ptr<float>(ws_.off_slot_logits);
            if (slot_state().prefix.has_logits())
                HIP(hipMemcpyAsync(rows + size_t(active_slot_) * vocab, stage, size_t(vocab) * sizeof(float),
                                   hipMemcpyDeviceToDevice, stream_.handle));
            active_slot_ = slot;
            if (slot_state().prefix.has_logits())
                HIP(hipMemcpyAsync(stage, rows + size_t(slot) * vocab, size_t(vocab) * sizeof(float),
                                   hipMemcpyDeviceToDevice, stream_.handle));
        }
        transfer.bind_target(kv_base());
        if (draft) {
            draft->bind_slot(slot);
            transfer.attach_assistant(draft->kv_cache_dev(), draft->kv_cache_bytes());
        }
    }

    KvTransfer transfer(size_t pinned_l2_cap_bytes = 0) {
        return KvTransfer(kv_base(), ws_, stream_.handle, d_vram_cache_.ptr,
                          ws_.kv_cache_vram_bytes, scratch_ptr<float>(ws_.off_logits),
                          pinned_l2_cap_bytes);
    }
    bool rewind_target_tail(std::span<const int> prompt) {
        if (!slot_state().prefix.rewind_last_chunk(prefix_key(), prompt))
            return false;
        if (sparse_)
            sparse_->truncate(0);
        // A divergent request used to start with reset(). Preserve its RNG state semantics.
        reset_sampler();
        return true;
    }

    const PrefixState &active_prefix() const { return slot_state().prefix; }
    void reset_sampler() { slot_state().rng_initialized = false; }

    SessionCache::State snapshot(const DFlashDrafter *drafter = nullptr,
                                 KvTransfer *transfer = nullptr) {
        SessionCache::State state{slot_state().prefix, {}, 0, slot_state().rng_seed, slot_state().rng_initialized, 0, {}, {},
                                  PayloadResidency::None, PayloadResidency::None};
        bool need_sync = false;
        const bool l1_active = (transfer && transfer->vram_capacity() > 0);
        if (slot_state().prefix.has_logits()) {
            if (l1_active) {
                state.logits_residency = PayloadResidency::DeviceResident;
            } else {
                state.logits.resize(vocab);
                state.logits_residency = PayloadResidency::Host;
                HIP(hipMemcpyAsync(state.logits.data(), scratch_ptr<float>(ws_.off_logits),
                                   vocab * sizeof(float), hipMemcpyDeviceToHost, stream_.handle));
                need_sync = true;
            }
        }
        if (slot_state().rng_initialized) {
            HIP(hipMemcpyAsync(&state.rng, slot_scalar<uint64_t>(ws_.off_rng_state),
                               sizeof(state.rng), hipMemcpyDeviceToHost, stream_.handle));
            need_sync = true;
        }
        if (need_sync)
            HIP(hipStreamSynchronize(stream_.handle));
        if (drafter && transfer && transfer->has_assistant() &&
            drafter->ctx_len() == slot_state().prefix.position() && drafter->ctx_len() > 0) {
            state.assistant_ctx_len = drafter->ctx_len();
            state.assistant_revision = drafter->revision();
            // When an L1 HBM2 cache pool is active, SessionCache::save copies D2D into L1
            // (and demotes to L2 Host RAM automatically only when L1 cannot fit it).
            if (l1_active) {
                state.assistant_residency = PayloadResidency::DeviceResident;
            } else {
                state.assistant_kv.resize(transfer->assistant_bytes(state.assistant_ctx_len));
                transfer->copy_assistant(state.assistant_ctx_len, state.assistant_kv.data(), false);
                state.assistant_residency = PayloadResidency::Host;
            }
        }
        return state;
    }

    void restore_snapshot(const SessionCache::State &state, DFlashDrafter *drafter = nullptr,
                          KvTransfer *transfer = nullptr) {
        bool need_sync = false;
        if (state.prefix.has_logits()) {
            if (state.logits_residency == PayloadResidency::DeviceResident) {
                // Logits were already restored straight into GPU scratch via L1 D2D.
            } else if (state.logits_residency == PayloadResidency::Host) {
                if (state.logits.size() != vocab)
                    throw std::invalid_argument("invalid logits");
                HIP(hipMemcpyAsync(scratch_ptr<float>(ws_.off_logits), state.logits.data(),
                                   vocab * sizeof(float), hipMemcpyHostToDevice, stream_.handle));
                need_sync = true;
            } else {
                throw std::invalid_argument("missing logits payload residency");
            }
        }
        if (state.initialized) {
            HIP(hipMemcpyAsync(slot_scalar<uint64_t>(ws_.off_rng_state), &state.rng,
                               sizeof(state.rng), hipMemcpyHostToDevice, stream_.handle));
            need_sync = true;
        }
        if (need_sync)
            HIP(hipStreamSynchronize(stream_.handle));
        if (sparse_)
            sparse_->truncate(0);
        slot_state().prefix.restore(state.prefix);
        slot_state().rng_initialized = state.initialized;
        slot_state().rng_seed = state.seed;
        if (drafter) {
            const bool assistant_meta_ok =
                transfer && transfer->has_assistant() &&
                state.assistant_ctx_len == state.prefix.position() &&
                state.assistant_ctx_len > 0 && state.assistant_revision == drafter->revision();
            if (assistant_meta_ok &&
                state.assistant_residency == PayloadResidency::DeviceResident) {
                // Assistant ring was already restored straight from L1 VRAM slab via D2D.
                drafter->set_ctx_len(state.assistant_ctx_len);
            } else if (assistant_meta_ok && state.assistant_residency == PayloadResidency::Host &&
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

    template <class RunChunk>
    void prefill_chunks(std::span<const int> suffix, const std::function<void(bool)> &checkpoint,
                        RunChunk run_chunk) {
        Event chunk_ev[2]{};
        size_t chunk_idx = 0;
        for (size_t off = 0; off < suffix.size();) {
            auto *turn = ServeTurn::current;
            auto begin_chunk = std::chrono::steady_clock::now();
            int chunk = turn ? turn->chunk(plan_.chunk) : plan_.chunk;
            auto sub = suffix.subspan(off, std::min(size_t(chunk), suffix.size() - off));
            run_chunk(off, sub);
            HIP(hipEventRecord(chunk_ev[chunk_idx % 2].handle, stream_.handle));
            if (chunk_idx >= 1)
                HIP(hipEventSynchronize(chunk_ev[(chunk_idx - 1) % 2].handle));
            ++chunk_idx;
            if (checkpoint)
                checkpoint(off + sub.size() == suffix.size());
            off += sub.size();
            if (turn && off < suffix.size()) {
                HIP(hipStreamSynchronize(stream_.handle));
                turn->prefill(std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - begin_chunk).count());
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
        int reused = slot_state().prefix.prepare(prefix_key(), prompt, limit);
        auto suffix = prompt.subspan(size_t(reused));
        prefill_chunks(suffix, checkpoint, [&](size_t, std::span<const int> sub) {
            slot_state().prefix.forward(sub, [&](int pos, std::span<const int> ids) {
                return forward_chunk(pos, ids, false, nullptr);
            });
        });
        if (ServeTurn::current) ServeTurn::current->start_decode();
        int token = sample_token(sampler);
        auto t_first = std::chrono::steady_clock::now();

        std::vector<int> out;
        out.reserve(size_t(limit));
        out.push_back(token);
        if (emit && !emit(token))
            limit = int(out.size());

        bool is_greedy = sampler.greedy();
        bool use_gpu_sampler = is_greedy || (sampler.top_k >= 0 && sampler.top_k <= 64);
        std::vector<double> step_times_ms;
        step_times_ms.reserve(size_t(limit));

        if (!ServeTurn::current && use_gpu_sampler && token != eos && token != eot && int(out.size()) < limit) {
            int32_t h_pos = int32_t(slot_state().prefix.position());
            int32_t h_tok = int32_t(token);
            HIP(hipMemcpyAsync(slot_scalar<int32_t>(ws_.off_decode_pos), &h_pos, sizeof(int32_t),
                               hipMemcpyHostToDevice, stream_.handle));
            HIP(hipMemcpyAsync(slot_scalar<int32_t>(ws_.off_decode_tok), &h_tok, sizeof(int32_t),
                               hipMemcpyHostToDevice, stream_.handle));
            if (!is_greedy)
                sync_rng(sampler.seed);

            while (token != eos && token != eot && int(out.size()) < limit) {
                auto s0 = std::chrono::steady_clock::now();
                slot_state().prefix.forward(std::span<const int>(&token, 1), [&](int pos, std::span<const int>) {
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
                slot_state().prefix.forward(std::span<const int>(&token, 1),
                                [&](int pos, std::span<const int> ids) {
                                    if (ServeTurn::current) {
                                        batch_forward(pos, 1, ids.data(), nullptr, false);
                                        return true;
                                    }
                                    return forward_chunk(pos, ids, false, nullptr, nullptr, nullptr,
                                                         false, 0, "decode");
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
            const auto last_splits = splits_for(std::max(0, slot_state().prefix.position() - 1));
            stats->launches_per_decode_step =
                (use_gpu_sampler && hip_graph_enabled_ && !hip_graph_failed_ &&
                 stats->graph_replays > 0)
                    ? 1
                    : count_decode_step_launches(last_splits, sampler, is_greedy);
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

        const auto sv = scratch_views();
        int32_t h_pos = int32_t(pos);
        int32_t h_id = int32_t(token_id);
        HIP(hipMemcpyAsync(sv.decode_pos, &h_pos, sizeof(int32_t), hipMemcpyHostToDevice,
                           stream_.handle));
        HIP(hipMemcpyAsync(sv.decode_tok, &h_id, sizeof(int32_t), hipMemcpyHostToDevice,
                           stream_.handle));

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
            if (lora_ != nullptr && lora_->has_embed()) {
                hipLaunchKernelGGL(embed_lookup_lora_norm, dim3(1), dim3(256), 0, stream_.handle,
                                   embed_codes_, embed_meta_, sv.decode_tok, lora_->embed_a(),
                                   lora_->embed_b_t(), lora_->rank(), lora_scale_, 1,
                                   int(WorkspacePlan::kHidden), vocab, sv.x);
            } else {
                hipLaunchKernelGGL(embed_lookup_norm, dim3(1), dim3(256), 0, stream_.handle,
                                   embed_codes_, embed_meta_, sv.decode_tok, 1,
                                   int(WorkspacePlan::kHidden), sv.x);
            }
        });

        auto profile_layer = [&](int layer_idx) -> LayerOpProfile {
            LayerOpProfile lp{};
            run_decode_layer(layer_idx, prof.op_splits, sv, [&](DecodeOp op, int, auto &&fn) {
                const double us = avg_op(fn);
                switch (op) {
                case DecodeOp::InNorm: lp.in_norm_us += us; break;
                case DecodeOp::Qkvg: lp.qkvg_us += us; break;
                case DecodeOp::QkvRope: lp.qkv_rope_us += us; break;
                case DecodeOp::Attn: lp.attn_us += us; break;
                case DecodeOp::Splitk: lp.splitk_us += us; break;
                case DecodeOp::A8: lp.a8_us += us; break;
                case DecodeOp::OProj: lp.o_us += us; break;
                case DecodeOp::PostAttn: lp.post_attn_us += us; break;
                case DecodeOp::GateUp: lp.gate_up_us += us; break;
                case DecodeOp::Swiglu: lp.swiglu_us += us; break;
                case DecodeOp::Down: lp.down_us += us; break;
                case DecodeOp::PostFfn: lp.post_ffn_us += us; break;
                default: break;
                }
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
                               reinterpret_cast<const uint32_t *>(sv.a8), sv.sums, sv.sx, vocab,
                               d_sample_vals_.as<float>(), d_sample_ids_.as<int32_t>());
            hipLaunchKernelGGL(greedy_stage2, dim3(1), dim3(256), 0, stream_.handle,
                               d_sample_vals_.as<float>(), d_sample_ids_.as<int32_t>(), num_blocks,
                               sv.out_id, nullptr);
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
        HIP(hipMemcpyAsync(sv.decode_pos, &h_pos, sizeof(int32_t), hipMemcpyHostToDevice,
                           stream_.handle));
        HIP(hipMemcpyAsync(sv.decode_tok, &h_id, sizeof(int32_t), hipMemcpyHostToDevice,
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
            prof.hip_graph ? 1 : last_decode_launches_;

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
        HIP(hipMemsetAsync(kv_base(), 0, ws_.slot_kv_bytes(), stream_.handle));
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
        slot_state().prefix.prepare(prefix_key(), prompt, limit);
        auto synthetic = prompt.first(prompt.size() - suffix);
        while (!synthetic.empty()) {
            auto part = synthetic.first(std::min(synthetic.size(), size_t(plan_.chunk)));
            slot_state().prefix.forward(part, [](int, std::span<const int>) { return false; });
            synthetic = synthetic.subspan(part.size());
        }
        if (drafter)
            drafter->set_ctx_len(slot_state().prefix.position());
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
            size_t max_argmax_blocks = std::max(4096u, verify_argmax_blocks(kPaddedVocab));
            d_dflash_batch_vals_.allocate(size_t(DFlashDrafter::kMaxBlock) * max_argmax_blocks *
                                          sizeof(float));
            d_dflash_batch_ids_.allocate(size_t(DFlashDrafter::kMaxBlock) * max_argmax_blocks *
                                         sizeof(int32_t));
            d_dflash_batch_preds_.allocate(size_t(DFlashDrafter::kMaxBlock + 1) * sizeof(int32_t));
            h_dflash_drafts_.allocate(size_t(DFlashDrafter::kMaxBlock) * sizeof(int32_t));
            h_dflash_preds_.allocate(size_t(DFlashDrafter::kMaxBlock + 1) * sizeof(int32_t));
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
        slot_state().prefix.prepare(prefix_key(), prompt, draft_block);

        std::filesystem::create_directories(out_dir);
        std::vector<uint16_t> all_taps;
        all_taps.reserve(prompt.size() * DFlashDrafter::kTapHidden);
        uint16_t *d_taps = d_dflash_taps_.as<uint16_t>();
        for (size_t off = 0; off < prompt.size(); off += size_t(plan_.chunk)) {
            auto sub = prompt.subspan(off, std::min(size_t(plan_.chunk), prompt.size() - off));
            slot_state().prefix.forward(sub, [&](int pos, std::span<const int> ids) {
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
            if (!f)
                throw std::runtime_error(std::string("failed to open ") + name);
            f.write(reinterpret_cast<const char *>(ptr), static_cast<std::streamsize>(bytes));
            if (!f)
                throw std::runtime_error(std::string("failed to write ") + name);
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
        if (!meta)
            throw std::runtime_error("failed to open meta.txt");
        meta << "prompt_len=" << prompt.size() << "\nanchor=" << anchor
             << "\nblock_size=" << draft_block << "\ndrafts=";
        for (size_t i = 0; i < trace.drafts.size(); ++i)
            meta << (i ? "," : "") << trace.drafts[i];
        meta << "\n";
        if (!meta)
            throw std::runtime_error("failed to write meta.txt");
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
        auto [sampling, adaptive_block, record_gpu_events, lookup, cost_policy, window_prefill,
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
        bool is_greedy = sampler.greedy();
        if (is_greedy) {
            sampling = DraftSampling::Off;
        } else {
            if (!drafter || sampling == DraftSampling::Off || forced_cycles ||
                sampler.top_k < 2 || sampler.top_k > 64)
                throw std::invalid_argument("unsupported speculative sampling configuration");
            lookup = false;
            if (sampling == DraftSampling::Auto)
                cost_policy = true;
        }

        if (!drafter && !lookup)
            throw std::invalid_argument("missing draft source");
        ensure_dflash_buffers(drafter != nullptr);
        const bool gpu_timing = (stats != nullptr && record_gpu_events);
        const int dcap0 = (drafter ? drafter->graph_captures() : graph_captures_);
        const int drep0 = (drafter ? drafter->graph_replays() : graph_replays_);
        auto t_start = std::chrono::steady_clock::now();

        int reused = slot_state().prefix.prepare(prefix_key(), prompt, limit);
        if (drafter && reused != drafter->ctx_len()) {
            slot_state().prefix.reset();
            drafter->reset();
            reused = slot_state().prefix.prepare(prefix_key(), prompt, limit);
        }
        auto suffix = prompt.subspan(size_t(reused));
        uint16_t *d_taps = drafter ? d_dflash_taps_.as<uint16_t>() : nullptr;
        // Assistant context KV is a per-token projection of target taps, with
        // no attention between prompt rows. Each snapshot needs a full SWA ring.
        int skip = 0;
        bool resume = false;
        double total_commit_ms = 0.0;
        prefill_chunks(suffix, checkpoint, [&](size_t off, std::span<const int> sub) {
            const int pos = reused + int(off);
            const bool drop = dflash_expired_prefix(int(suffix.size() - off), plan_.chunk,
                                                    DFlashDrafter::kWindow, drafter && window_prefill && !ServeTurn::current,
                                                    pos, checkpoint_tokens, tail_checkpoint) > 0;
            auto *taps = drop ? nullptr : d_taps;
            slot_state().prefix.forward(sub, [&](int pos, std::span<const int> ids) {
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
        });
        const double prefill_commit_ms = total_commit_ms;
        if (ServeTurn::current) {
            ServeTurn::current->start_decode();
            ServeTurn::current->speculative = drafter != nullptr;
            d_taps = storage(current_slot())->taps;
        }
        int anchor = sample_token(sampler);
        auto t_first = std::chrono::steady_clock::now();

        std::vector<int> out;
        out.reserve(size_t(limit));
        out.push_back(anchor);
        if (emit && !emit(anchor))
            limit = int(out.size());

        SpeculativeScheduler scheduler(SpeculativeSchedulerConfig{
            .draft_block = draft_block,
            .chunk_size = ServeTurn::current ? 16 : plan_.chunk,
            .capacity = plan_.capacity,
            .has_assistant = (drafter != nullptr),
            .adaptive_block = adaptive_block,
            .lookup = lookup,
            .cost_policy = cost_policy,
            .sampling = sampling,
            .calibration = sampling == DraftSampling::Auto
                               ? slot_state().calibration.for_request(
                                     sampler, InferenceTrace::current != nullptr, gpu_timing)
                               : nullptr,
            .decoders = ServeTurn::current ? ServeTurn::current->decoders : nullptr,
        });

        struct MuseSpeculativeDriver {
            ~MuseSpeculativeDriver() noexcept {
                if (engine.stream_.handle)
                    (void)hipStreamSynchronize(engine.stream_.handle);
            }
            MuseEngine &engine;
            DFlashDrafter *drafter;
            const SamplerConfig &sampler;
            uint16_t *d_taps;
            uint32_t *kv_local;
            size_t layer_stride_u32;
            bool gpu_timing;
            double &total_commit_ms;
            double sum_fwd_ms = 0.0;
            double sum_head_ms = 0.0;
            double sum_sel_ms = 0.0;
            double sum_verify_ms = 0.0;
            double sum_rollback_ms = 0.0;
            bool sampled = false;
            double target_ms = 0, rejection_ms = 0, proposal_ms = 0;
            HipGraphSlot sample_graphs[3][2]{};
            Event ev_sample{}, ev_reject{};
            Event ev_v0, ev_v1, ev_rb0, ev_rb1, ev_cm0, ev_cm1;
            DFlashTimingEvents dev_ev{};
            bool pending_rb_ev = false;
            bool pending_cm_ev = false;

            static double event_ms(hipEvent_t a, hipEvent_t b) {
                float ms = 0.0f;
                HIP(hipEventElapsedTime(&ms, a, b));
                return double(ms);
            }

            void harvest_deferred() {
                if (pending_rb_ev) {
                    sum_rollback_ms += event_ms(ev_rb0.handle, ev_rb1.handle);
                    pending_rb_ev = false;
                }
                if (pending_cm_ev) {
                    total_commit_ms += event_ms(ev_cm0.handle, ev_cm1.handle);
                    pending_cm_ev = false;
                }
            }

            int position() const { return engine.slot_state().prefix.position(); }

            void ensure_capacity_for_token(int pos, int tok) {
                engine.plan_.validate(pos, std::span<const int>(&tok, 1));
            }

            void flush_deferred_events() {
                if (pending_rb_ev || pending_cm_ev) {
                    HIP(hipStreamSynchronize(engine.stream_.handle));
                    harvest_deferred();
                }
            }

            int step_standalone(int verify_pos, int anchor, int done, bool &device_ready) {
                if (drafter) {
                    auto *tap_dst = d_taps + size_t(done) * DFlashDrafter::kTapHidden;
                    engine.slot_state().prefix.forward(std::span<const int>(&anchor, 1),
                                           [&](int pos, std::span<const int> ids) {
                                               if (ServeTurn::current) {
                                                   engine.batch_forward(pos, 1, ids.data(), tap_dst, false);
                                                   return true;
                                               }
                                               return engine.forward_chunk(pos, ids, false, nullptr,
                                                                           tap_dst, nullptr, false, 0, "decode");
                                           });
                    return engine.sample_token(sampler);
                }
                if (!device_ready) {
                    HIP(hipMemcpyAsync(engine.slot_scalar<int32_t>(engine.ws_.off_decode_pos),
                                       &verify_pos, sizeof(int), hipMemcpyHostToDevice,
                                       engine.stream_.handle));
                    HIP(hipMemcpyAsync(engine.slot_scalar<int32_t>(engine.ws_.off_decode_tok),
                                       &anchor, sizeof(int), hipMemcpyHostToDevice,
                                       engine.stream_.handle));
                    device_ready = true;
                }
                engine.slot_state().prefix.forward(std::span<const int>(&anchor, 1), [&](int pos, auto) {
                    return engine.run_decode_device_step(pos, sampler);
                });
                HIP(hipStreamSynchronize(engine.stream_.handle));
                return *engine.host_token_;
            }

            void finish_standalone_batch(int done, bool sync_for_cost) {
                if (done > 0 && drafter) {
                    if (gpu_timing)
                        HIP(hipEventRecord(ev_cm0.handle, engine.stream_.handle));
                    drafter->commit_context(engine.stream_.handle, d_taps, done, nullptr);
                    if (gpu_timing) {
                        HIP(hipEventRecord(ev_cm1.handle, engine.stream_.handle));
                        pending_cm_ev = true;
                    }
                }
                if (sync_for_cost && drafter)
                    HIP(hipStreamSynchronize(engine.stream_.handle));
            }

            void sample_rows(int rows, bool probabilistic) {
                auto stream = engine.stream_.handle;
                auto *values = engine.d_dflash_batch_vals_.as<float>();
                auto *ids = engine.d_dflash_batch_ids_.as<int32_t>();
                auto *preds = engine.d_dflash_batch_preds_.as<int32_t>();
                auto *samples = drafter->samples();
                auto enqueue = [&] {
                    hipLaunchKernelGGL(HIP_KERNEL_NAME(topk_stage1<64, true>), dim3(64, rows),
                                       dim3(256), 0, stream,
                                       engine.scratch_ptr<float>(engine.ws_.off_logits), vocab,
                                       sampler.top_k, values, ids);
                    hipLaunchKernelGGL(topk_topp_sample_stage2, dim3(1, rows), dim3(256), 0,
                                       stream, values, ids, 64 * sampler.top_k, sampler.top_k,
                                       sampler.temperature, sampler.top_p, nullptr, preds, samples);
                    if (gpu_timing) HIP(hipEventRecord(ev_sample.handle, stream));
                    if (probabilistic)
                        hipLaunchKernelGGL(reject_drafts, dim3(rows - 1), dim3(64), 0, stream,
                                           samples, drafter->draft_out_dev(), preds);
                    hipLaunchKernelGGL(matching_prefix, dim3(1), dim3(64), 0, stream, samples,
                                       drafter->draft_out_dev(), preds, rows, probabilistic);
                    if (gpu_timing) HIP(hipEventRecord(ev_reject.handle, stream));
                };
                // Request-local graphs bind only this sampler's temperature, K and P.
                auto &graph = sample_graphs[rows == 4 ? 0 : rows == 8 ? 1 : 2][probabilistic];
                if (gpu_timing || !engine.hip_graph_enabled_ || InferenceTrace::current ||
                    (!graph.valid() && !graph.capture(stream, enqueue)) || !graph.launch(stream)) {
                    if (graph.valid())
                        graph.reset();
                    enqueue();
                }
            }

            VerifyResult verify_block(int verify_pos, int anchor, const SpeculativeStepPlan &step,
                              std::span<const int> drafts, std::vector<int> &verify_ids,
                              std::vector<int32_t> &preds) {
                const int cur_block = step.choice.block;
                const bool from_lookup = (step.choice.source == DraftSource::Lookup);
                const bool need_swa_backup = (verify_pos + cur_block > engine.plan_.ring);
                verify_ids[0] = anchor;
                int32_t *h_preds = engine.h_dflash_preds_.as<int32_t>();

                const bool device_draft = !step.is_forced && !from_lookup;
                bool probabilistic = step.choice.source == DraftSource::Probabilistic;
                if (sampled)
                    hipLaunchKernelGGL(prepare_spec_samples, dim3(1), dim3(64), 0,
                                       engine.stream_.handle, drafter->samples(),
                                       engine.slot_scalar<uint64_t>(engine.ws_.off_rng_state),
                                       sampler.temperature);
                std::optional<DFlashDrafter::Head> head;
                auto *turn = ServeTurn::current;
                if (device_draft && turn && !gpu_timing && !InferenceTrace::current &&
                    turn->decoders->load() > 1 && cur_block <= 8) {
                    const int slot = engine.current_slot();
                    auto *saved = engine.storage(slot);
                    drafter->prepare_head(engine.stream_.handle, anchor, cur_block, saved->draft_hidden);
                    head.emplace(DFlashDrafter::Head{slot, anchor, cur_block, probabilistic,
                                                    saved->draft_hidden, saved->ids});
                } else if (device_draft) {
                    drafter->draft_block_async(engine.stream_.handle, anchor, cur_block,
                                               gpu_timing ? &dev_ev : nullptr, probabilistic);
                    hipLaunchKernelGGL(dflash_pack_verify_ids_kernel, dim3(1), dim3(64), 0,
                                       engine.stream_.handle, int32_t(anchor),
                                       drafter->draft_out_dev(), cur_block,
                                       engine.scratch_ptr<int32_t>(engine.ws_.off_ids));
                } else {
                    std::copy(drafts.begin(), drafts.end(), verify_ids.begin() + 1);
                }

                // Both sources use the same target pass. Publish prefix metadata only after
                // the predictions and (for device drafts) the actual token IDs are available.
                if (need_swa_backup) {
                    hipLaunchKernelGGL(
                        dflash_backup_swa_slots_kernel,
                        dim3(unsigned(cur_block), unsigned(WorkspacePlan::kLocalLayers * 2)),
                        dim3(128), 0, engine.stream_.handle, kv_local, layer_stride_u32,
                        verify_pos, engine.plan_.ring,
                        (ServeTurn::current ? engine.storage(engine.current_slot())->backup : engine.d_dflash_swa_backup_.as<uint32_t>()));
                }
                if (gpu_timing)
                    HIP(hipEventRecord(ev_v0.handle, engine.stream_.handle));
                try {
                    auto host_ids = device_draft ? std::span<const int>{}
                                                 : std::span<const int>(verify_ids);
                    if (ServeTurn::current) {
                        engine.batch_forward(verify_pos, cur_block, host_ids.data(), d_taps, true,
                                             !sampled, drafter, head ? &*head : nullptr);
                    } else engine.forward_chunk(
                        verify_pos, host_ids, true, nullptr, d_taps,
                        sampled ? nullptr : engine.d_dflash_batch_preds_.as<int32_t>(),
                        device_draft, cur_block, "verify", true, sampled);
                    if (gpu_timing)
                        HIP(hipEventRecord(ev_v1.handle, engine.stream_.handle));
                    if (sampled) {
                        sample_rows(cur_block, probabilistic);
                    }
                    if (device_draft && !sampled) {
                        HIP(hipMemcpyAsync(engine.h_dflash_drafts_.ptr, drafter->draft_out_dev(),
                                           size_t(cur_block - 1) * sizeof(int32_t),
                                           hipMemcpyDeviceToHost, engine.stream_.handle));
                    }
                    HIP(hipMemcpyAsync(h_preds, engine.d_dflash_batch_preds_.ptr,
                                       size_t(cur_block + sampled) * sizeof(int32_t), hipMemcpyDeviceToHost,
                                       engine.stream_.handle));
                    HIP(hipStreamSynchronize(engine.stream_.handle));
                    if (sampled) {
                        if (h_preds[cur_block] < 0 || h_preds[cur_block] >= cur_block)
                            throw std::runtime_error("invalid GPU match count");
                        std::copy_n(h_preds, h_preds[cur_block], verify_ids.begin() + 1);
                    } else if (device_draft) {
                        std::copy_n(engine.h_dflash_drafts_.as<int32_t>(), cur_block - 1,
                                    verify_ids.begin() + 1);
                    }
                    std::copy_n(h_preds, cur_block, preds.begin());
                    // Workspace row zero is not the last committed row.
                    int valid = sampled ? h_preds[cur_block] + 1 : cur_block;
                    engine.slot_state().prefix.forward(std::span(verify_ids).first(valid),
                                           [](int, std::span<const int>) { return false; });
                } catch (...) {
                    engine.slot_state().prefix.reset();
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
                    if (sampled) {
                        target_ms += event_ms(ev_v1.handle, ev_sample.handle);
                        if (probabilistic) {
                            proposal_ms += event_ms(dev_ev.ev_head.handle, dev_ev.ev_sel.handle);
                            rejection_ms += event_ms(ev_sample.handle, ev_reject.handle);
                        }
                    }
                }
                return {need_swa_backup, sampled ? h_preds[cur_block] : -1};
            }

            void rollback_and_commit(int verify_pos, int kv_commit, int cur_block,
                                     bool need_swa_backup, bool sync_for_cost) {
                if (sampled)
                    HIP(hipMemcpyAsync(engine.slot_scalar<uint64_t>(engine.ws_.off_rng_state),
                                       &drafter->samples()->after[kv_commit - 1], sizeof(uint64_t),
                                       hipMemcpyDeviceToDevice, engine.stream_.handle));
                if (kv_commit < cur_block) {
                    if (gpu_timing)
                        HIP(hipEventRecord(ev_rb0.handle, engine.stream_.handle));
                    if (need_swa_backup) {
                        hipLaunchKernelGGL(
                            dflash_restore_swa_slots_kernel,
                            dim3(unsigned(cur_block - kv_commit),
                                 unsigned(WorkspacePlan::kLocalLayers * 2)),
                            dim3(128), 0, engine.stream_.handle, kv_local, layer_stride_u32,
                            verify_pos, kv_commit, cur_block, engine.plan_.ring,
                            (ServeTurn::current ? engine.storage(engine.current_slot())->backup : engine.d_dflash_swa_backup_.as<uint32_t>()));
                        engine.slot_state().prefix.rollback_restored_ring(size_t(verify_pos + kv_commit));
                    } else {
                        engine.slot_state().prefix.rollback(size_t(verify_pos + kv_commit));
                    }
                    if (gpu_timing) {
                        HIP(hipEventRecord(ev_rb1.handle, engine.stream_.handle));
                        pending_rb_ev = true;
                    }
                }
                if (drafter) {
                    if (gpu_timing)
                        HIP(hipEventRecord(ev_cm0.handle, engine.stream_.handle));
                    drafter->commit_context(engine.stream_.handle, d_taps, kv_commit, nullptr);
                    if (gpu_timing) {
                        HIP(hipEventRecord(ev_cm1.handle, engine.stream_.handle));
                        pending_cm_ev = true;
                    }
                }
                if (sync_for_cost)
                    HIP(hipStreamSynchronize(engine.stream_.handle));
            }
        };
        static_assert(SpeculativeDriverPort<MuseSpeculativeDriver>);

        MuseSpeculativeDriver driver{
            .engine = *this,
            .drafter = drafter,
            .sampler = sampler,
            .d_taps = d_taps,
            .kv_local = static_cast<uint32_t *>(kv_base()),
            .layer_stride_u32 = ws_.kv_local_per_layer_kv_bytes / sizeof(uint32_t),
            .gpu_timing = gpu_timing,
            .total_commit_ms = total_commit_ms,
            .sum_fwd_ms = 0.0,
            .sum_head_ms = 0.0,
            .sum_sel_ms = 0.0,
            .sum_verify_ms = 0.0,
            .sum_rollback_ms = 0.0,
            .sampled = !is_greedy,
            .ev_v0 = {},
            .ev_v1 = {},
            .ev_rb0 = {},
            .ev_rb1 = {},
            .ev_cm0 = {},
            .ev_cm1 = {},
            .dev_ev = {},
            .pending_rb_ev = false,
            .pending_cm_ev = false,
        };
        auto summary = run_speculative_loop(driver, scheduler, prompt, anchor, limit, eos, eot,
                                            forced_cycles, out, emit);
        auto t_end = std::chrono::steady_clock::now();

        size_t free_vram = 0, total_vram = 0;
        if (stats || run_stats) {
            HIP(hipMemGetInfo(&free_vram, &total_vram));
            peak_vram_bytes_ = std::max(peak_vram_bytes_, total_vram - free_vram);
        }
        if (stats) {
            if (!is_greedy && summary.cycles)
                stats->sampling_mode = !summary.probabilistic_cycles ? "greedy" :
                    summary.probabilistic_cycles == summary.cycles ? "probabilistic" : "mixed";
            if (!summary.cycles)
                stats->fallback_reason = scheduler.total_bypass_steps() ? "cooldown" : "target";
            stats->accepted_tokens = summary.matched_emitted;
            stats->rejected_tokens = summary.rejected;
            stats->verified_emitted = summary.verified_emitted;
            stats->timed = gpu_timing;
            stats->draft_sample_ms = driver.proposal_ms;
            stats->target_sample_ms = driver.target_ms;
            stats->rejection_ms = driver.rejection_ms;
            stats->skipped_prefill_tokens = skip;
            stats->calibration_cycles = scheduler.calibration_cycles();
            stats->calibration_ms = scheduler.calibration_ms();
            stats->block_cycles = scheduler.block_cycles();
            stats->lookup_hits = scheduler.lookup_hits();
            stats->lookup_accepted = scheduler.lookup_accepted();
            stats->lookup_ms = scheduler.lookup_ms();
            stats->block_size = adaptive_block ? 0 : draft_block;
            stats->bypass_steps = scheduler.total_bypass_steps();
            stats->block_transitions = adaptive_block ? scheduler.policy().transitions : 0;
            stats->prompt_tokens = int(prompt.size());
            stats->generated_tokens = int(out.size());
            stats->cycles = summary.cycles;
            stats->total_proposed = summary.total_proposed;
            stats->total_accepted_drafts = summary.total_accepted;
            stats->accept_rate = (summary.total_proposed > 0)
                                     ? (double(summary.total_accepted) /
                                        double(summary.total_proposed))
                                     : 0.0;
            int decode_steps = int(out.size()) - 1;
            stats->mean_tokens_per_cycle =
                (summary.cycles > 0) ? (double(summary.verified_emitted) / double(summary.cycles)) : 0.0;
            stats->prefill_ms = std::chrono::duration<double, std::milli>(t_first - t_start).count();
            stats->decode_ms = std::chrono::duration<double, std::milli>(t_end - t_first).count();
            stats->decode_tok_s =
                (stats->decode_ms > 0.0 && decode_steps > 0)
                    ? (double(decode_steps) * 1000.0 / stats->decode_ms)
                    : 0.0;
            if (!summary.cycle_times_ms.empty()) {
                auto sorted = summary.cycle_times_ms;
                std::sort(sorted.begin(), sorted.end());
                stats->cycle_p50_ms = sorted[sorted.size() / 2];
                stats->cycle_p95_ms =
                    sorted[std::min(sorted.size() - 1, (sorted.size() * 95) / 100)];
            }
            stats->prefill_commit_ms = prefill_commit_ms;
            stats->draft_commit_ms = total_commit_ms;
            stats->draft_fwd_ms = driver.sum_fwd_ms;
            stats->draft_head_ms = driver.sum_head_ms;
            stats->draft_selector_ms = driver.sum_sel_ms;
            stats->target_verify_ms = driver.sum_verify_ms;
            stats->rollback_ms = driver.sum_rollback_ms;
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
            if (!summary.step_times_ms.empty()) {
                auto sorted = summary.step_times_ms;
                std::sort(sorted.begin(), sorted.end());
                run_stats->decode_p50_ms = sorted[sorted.size() / 2];
                run_stats->decode_p95_ms =
                    sorted[std::min(sorted.size() - 1, (sorted.size() * 95) / 100)];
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
