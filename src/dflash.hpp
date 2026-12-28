#pragma once
#include "container.hpp"
#include "device.hpp"
#include "dflash_kernels.hpp"
#include "hip_bench.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace muse {

struct DFlashTiming {
    double commit_ms = 0.0;
    double fwd_ms = 0.0;
    double head_ms = 0.0;
    double selector_ms = 0.0;
    double total_ms = 0.0;
};

struct DFlashTimingEvents {
    Event ev_start, ev_fwd, ev_head, ev_sel;
};

struct DFlashTrace {
    int block_size = 16;
    std::vector<float> embed;
    std::vector<std::vector<float>> layers;
    std::vector<float> final_norm;
    std::vector<float> logits;
    std::vector<int32_t> cand_ids;
    std::vector<float> unary_logits;
    std::vector<int> drafts;
};

class DFlashDrafter {
public:
    static constexpr const char *kAssistantRevision = "1966a87abdb368b106ae19d1382667ecf6d0b928";
    static constexpr int kNumLayers = 5;
    static constexpr int kNumTaps = 5;
    static constexpr int kHidden = 6656;
    static constexpr int kTapHidden = kNumTaps * kHidden;  // 33280
    static constexpr int kInter = 19968;
    static constexpr int kGateUp = 2 * kInter;  // 39936
    static constexpr int kQHeads = 32;
    static constexpr int kKvHeads = 8;
    static constexpr int kHeadDim = 128;
    static constexpr int kQDim = kQHeads * kHeadDim;    // 4096
    static constexpr int kKvDim = kKvHeads * kHeadDim;  // 1024
    static constexpr int kQkvDim = kQDim + 2 * kKvDim;  // 6144
    static constexpr int kVocab = 202048;
    static constexpr int kConvProjDim = 1664;
    static constexpr int kWindow = 2048;
    static constexpr int kMaxBlock = 16;
    static constexpr int kAttnMaxSplits = 16;
    static constexpr int kCommitBatch = 64;
    static constexpr int kMaskTokenId = 201818;
    static constexpr int kSelectorRank = 256;
    static constexpr int kSelectorTopK = 16;
    static constexpr int kTopkChunks = 64;
    static constexpr float kRmsEps = 1e-5f;
    static constexpr double kRopeTheta = 500000.0;

    DFlashDrafter(const std::string &assistant_path, const uint32_t *target_embed_codes,
                  const Params *target_embed_meta, const uint32_t *target_lm_head_codes,
                  const Params *target_lm_head_meta, hipStream_t stream,
                  bool verify_tensor_sha = true)
        : embed_codes_(target_embed_codes), embed_meta_(target_embed_meta),
          lm_head_codes_(target_lm_head_codes), lm_head_meta_(target_lm_head_meta) {
        if (!embed_codes_ || !embed_meta_ || !lm_head_codes_ || !lm_head_meta_)
            throw std::invalid_argument("DFlashDrafter requires valid shared target embed/lm_head pointers");

        Container cnt = Container::open(assistant_path, kAssistantRevision);
        if (cnt.tensor_count() != 107)
            throw std::runtime_error("unexpected assistant section count: " +
                                     std::to_string(cnt.tensor_count()));

        struct UploadItem {
            const TensorEntry *entry;
            size_t dev_off;
            const void **ptr_slot;
        };
        struct RepackItem {
            size_t codes_off;
            size_t meta_off;
            unsigned n;
            unsigned k;
        };
        std::vector<UploadItem> items;
        std::vector<RepackItem> repacks;
        size_t w_cursor = 0;

        auto align_up = [](size_t v, size_t a) {
            size_t rem = v % a;
            return rem == 0 ? v : v + (a - rem);
        };
        auto queue_req = [&](const std::string &name, uint8_t dtype,
                             std::initializer_list<uint64_t> shape, const void **slot) {
            const TensorEntry &e = cnt.require(name, dtype, shape);
            w_cursor = align_up(w_cursor, 256);
            items.push_back(UploadItem{&e, w_cursor, slot});
            w_cursor += size_t(e.nbytes);
        };

        auto queue_w4 = [&](const std::string &prefix, uint64_t rows, uint64_t cols,
                            const uint32_t *&c_slot, const Params *&m_slot) {
            const TensorEntry &ec = cnt.require(prefix + ".codes", DtypeU8, {rows, cols / 2});
            w_cursor = align_up(w_cursor, 256);
            size_t c_off = w_cursor;
            items.push_back(UploadItem{&ec, c_off, reinterpret_cast<const void **>(&c_slot)});
            w_cursor += size_t(ec.nbytes);
            const TensorEntry &em = cnt.require(prefix + ".meta", DtypeF16, {rows, cols / 256, 2});
            w_cursor = align_up(w_cursor, 256);
            size_t m_off = w_cursor;
            items.push_back(UploadItem{&em, m_off, reinterpret_cast<const void **>(&m_slot)});
            w_cursor += size_t(em.nbytes);
            repacks.push_back(RepackItem{c_off, m_off, unsigned(rows), unsigned(cols)});
        };
        auto queue_w4_qkv = [&](const std::string &ap, const uint32_t *&c_slot,
                                const Params *&m_slot) {
            const TensorEntry &qc = cnt.require(ap + "q_proj.codes", DtypeU8, {kQDim, kHidden / 2});
            const TensorEntry &kc = cnt.require(ap + "k_proj.codes", DtypeU8, {kKvDim, kHidden / 2});
            const TensorEntry &vc = cnt.require(ap + "v_proj.codes", DtypeU8, {kKvDim, kHidden / 2});
            const TensorEntry &qm =
                cnt.require(ap + "q_proj.meta", DtypeF16, {kQDim, kHidden / 256, 2});
            const TensorEntry &km =
                cnt.require(ap + "k_proj.meta", DtypeF16, {kKvDim, kHidden / 256, 2});
            const TensorEntry &vm =
                cnt.require(ap + "v_proj.meta", DtypeF16, {kKvDim, kHidden / 256, 2});
            w_cursor = align_up(w_cursor, 256);
            size_t c_off = w_cursor;
            items.push_back(UploadItem{&qc, c_off, reinterpret_cast<const void **>(&c_slot)});
            items.push_back(UploadItem{&kc, c_off + size_t(qc.nbytes), nullptr});
            items.push_back(
                UploadItem{&vc, c_off + size_t(qc.nbytes) + size_t(kc.nbytes), nullptr});
            w_cursor += size_t(qc.nbytes) + size_t(kc.nbytes) + size_t(vc.nbytes);

            w_cursor = align_up(w_cursor, 256);
            size_t m_off = w_cursor;
            items.push_back(UploadItem{&qm, m_off, reinterpret_cast<const void **>(&m_slot)});
            items.push_back(UploadItem{&km, m_off + size_t(qm.nbytes), nullptr});
            items.push_back(
                UploadItem{&vm, m_off + size_t(qm.nbytes) + size_t(km.nbytes), nullptr});
            w_cursor += size_t(qm.nbytes) + size_t(km.nbytes) + size_t(vm.nbytes);
            repacks.push_back(RepackItem{c_off, m_off, unsigned(kQkvDim), unsigned(kHidden)});
        };
        auto queue_bf16 = [&](const std::string &name, std::initializer_list<uint64_t> shape,
                              const uint16_t *&slot) {
            queue_req(name, DtypeBF16, shape, reinterpret_cast<const void **>(&slot));
        };

        queue_w4("fc", kHidden, kTapHidden, fc_codes_, fc_meta_);
        queue_bf16("hidden_norm.weight", {kHidden}, hidden_norm_);
        queue_bf16("norm.weight", {kHidden}, final_norm_);
        queue_bf16("candidate_selector.hidden_projection.weight", {kSelectorRank, kHidden},
                   sel_proj_);
        queue_bf16("candidate_selector.predecessor_codebook", {kVocab, kSelectorRank}, sel_pred_);
        queue_bf16("candidate_selector.successor_codebook", {kVocab, kSelectorRank}, sel_succ_);

        for (int i = 0; i < kNumLayers; ++i) {
            std::string lp = "layers." + std::to_string(i) + ".";
            std::string ap = lp + "self_attn.";
            std::string mp = lp + "mlp.";
            auto &L = layers_[i];
            queue_bf16(lp + "input_layernorm.weight", {kHidden}, L.in_norm);
            queue_bf16(lp + "post_attention_layernorm.weight", {kHidden}, L.post_attn_norm);
            queue_bf16(lp + "attention_conv.base_kernel", {2, 2, kHidden}, L.attn_conv_base);
            queue_bf16(lp + "attention_conv.kernel_projection.weight", {kConvProjDim, kHidden},
                       L.attn_conv_proj);
            queue_bf16(lp + "mlp_conv.base_kernel", {2, 2, kHidden}, L.mlp_conv_base);
            queue_bf16(lp + "mlp_conv.kernel_projection.weight", {kConvProjDim, kHidden},
                       L.mlp_conv_proj);
            queue_bf16(ap + "q_norm.weight", {kHeadDim}, L.q_norm);
            queue_bf16(ap + "k_norm.weight", {kHeadDim}, L.k_norm);
            queue_w4_qkv(ap, L.qkv_codes, L.qkv_meta);
            queue_w4(ap + "o_proj", kHidden, kQDim, L.o_codes, L.o_meta);
            queue_w4(mp + "gate_up", kGateUp, kHidden, L.gu_codes, L.gu_meta);
            queue_w4(mp + "down_proj", kHidden, kInter, L.dn_codes, L.dn_meta);
        }

        weights_bytes_ = align_up(w_cursor, 4096);
        d_weights_.allocate(weights_bytes_);
        auto *w_base = static_cast<uint8_t *>(d_weights_.ptr);
        size_t max_nb = 0;
        for (const auto &it : items) {
            if (it.ptr_slot)
                *it.ptr_slot = w_base + it.dev_off;
            max_nb = std::max(max_nb, size_t(it.entry->nbytes));
        }

        PinnedBuffer stage;
        stage.allocate(max_nb);
        for (const auto &it : items) {
            cnt.read_tensor(*it.entry, stage.ptr, verify_tensor_sha);
            HIP(hipMemcpyAsync(w_base + it.dev_off, stage.ptr, size_t(it.entry->nbytes),
                               hipMemcpyHostToDevice, stream));
            HIP(hipStreamSynchronize(stream));
        }

        constexpr size_t kRepackScratchBytes = 16u * 1024u * 1024u;
        Buffer d_repack_scratch;
        d_repack_scratch.allocate(kRepackScratchBytes);
        for (const auto &rp : repacks) {
            HIP(repack_w4a16_projection(stream, reinterpret_cast<uint32_t *>(w_base + rp.codes_off),
                                        reinterpret_cast<Params *>(w_base + rp.meta_off), rp.n,
                                        rp.k, d_repack_scratch.ptr, kRepackScratchBytes));
        }
        HIP(hipStreamSynchronize(stream));

        // Allocate SWA-2048 BF16 KV ring cache (40 MB total).
        size_t ring_elems = size_t(kWindow) * kKvDim;
        kv_bytes_ = size_t(kNumLayers) * 2u * ring_elems * sizeof(uint16_t);
        d_kv_cache_.allocate(kv_bytes_);
        auto *kv_base = d_kv_cache_.as<uint16_t>();
        for (int i = 0; i < kNumLayers; ++i) {
            layers_[i].k_ring = kv_base + (size_t(i) * 2u + 0u) * ring_elems;
            layers_[i].v_ring = kv_base + (size_t(i) * 2u + 1u) * ring_elems;
        }

        allocate_scratch();
        h_state_.allocate(2u * sizeof(int32_t));
        HIP(hipStreamSynchronize(stream));
    }

    DFlashDrafter(const DFlashDrafter &) = delete;
    DFlashDrafter &operator=(const DFlashDrafter &) = delete;
    ~DFlashDrafter() { destroy_graphs(); }

    void reset() { ctx_len_ = 0; }
    int ctx_len() const { return ctx_len_; }
    void set_ctx_len(int n) {
        if (n < 0)
            throw std::invalid_argument("assistant ctx_len must be non-negative");
        ctx_len_ = n;
    }
    void *kv_cache_dev() { return d_kv_cache_.ptr; }
    const void *kv_cache_dev() const { return d_kv_cache_.ptr; }
    size_t kv_cache_bytes() const { return kv_bytes_; }
    std::string revision() const { return kAssistantRevision; }
    size_t vram_bytes() const { return weights_bytes_ + kv_bytes_ + scratch_bytes_; }
    const int32_t *draft_out_dev() const { return d_draft_out_; }
    int graph_captures() const { return graph_captures_; }
    int graph_replays() const { return graph_replays_; }
    void set_graph_enabled(bool enabled) {
        if (!enabled)
            destroy_graphs();
        graph_enabled_ = enabled;
    }

    void commit_context(hipStream_t stream, const uint16_t *d_taps_bf16, int count,
                        double *elapsed_ms = nullptr) {
        if (count <= 0)
            return;
        Event e0, e1;
        if (elapsed_ms)
            HIP(hipEventRecord(e0.handle, stream));

        for (int off = 0; off < count; off += kCommitBatch) {
            int batch = std::min(kCommitBatch, count - off);
            const uint16_t *taps_ptr = d_taps_bf16 + size_t(off) * kTapHidden;
            launch_w4a16_projection<true, kProjectionRows>(
                stream, fc_codes_, fc_meta_, taps_ptr, kTapHidden, unsigned(batch), kHidden,
                kTapHidden, d_h_, kHidden);
            hipLaunchKernelGGL(dflash_rmsnorm_bf16_kernel, dim3(batch), dim3(256), 0, stream, d_h_,
                               hidden_norm_, unsigned(kHidden), kRmsEps, d_ctx_h_);
            constexpr size_t kGroupsHidden = kHidden / 256;
            for (int i = 0; i < kNumLayers; ++i) {
                const auto &L = layers_[i];
                const uint32_t *kv_codes = L.qkv_codes + size_t(kQDim) * kGroupsHidden * 32u;
                const Params *kv_meta = L.qkv_meta + size_t(kQDim) * kGroupsHidden;
                launch_w4a16_projection<true, kProjectionRows>(
                    stream, kv_codes, kv_meta, d_ctx_h_, kHidden, unsigned(batch), 2u * kKvDim,
                    kHidden, d_qkv_, 2u * kKvDim);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(dflash_head_norm_rope_bf16_kernel<true>),
                                   dim3(kKvHeads, batch), dim3(64), 0, stream, d_qkv_, L.k_norm,
                                   unsigned(kKvHeads), ctx_len_, kWindow, kRmsEps, kRopeTheta,
                                   L.k_ring, unsigned(2 * kKvDim));
                hipLaunchKernelGGL(dflash_commit_v_ring_bf16_kernel, dim3(kKvHeads, batch),
                                   dim3(64), 0, stream, d_qkv_ + kKvDim, unsigned(kKvHeads),
                                   ctx_len_, kWindow, L.v_ring, unsigned(2 * kKvDim));
            }
            ctx_len_ += batch;
        }

        if (elapsed_ms) {
            HIP(hipEventRecord(e1.handle, stream));
            HIP(hipEventSynchronize(e1.handle));
            float ms = 0.0f;
            HIP(hipEventElapsedTime(&ms, e0.handle, e1.handle));
            *elapsed_ms = double(ms);
        }
    }

    void draft_block_async(hipStream_t stream, int anchor_token, int block_size,
                           DFlashTimingEvents *events = nullptr) {
        int bidx = block_index(block_size);
        int ctx_count = std::min(ctx_len_, kWindow);
        int splits = dflash_attn_splits(ctx_count + block_size);
        int sidx = split_index(splits);

        auto *hs = h_state_.as<int32_t>();
        hs[0] = int32_t(anchor_token);
        hs[1] = int32_t(ctx_len_);
        HIP(hipMemcpyAsync(d_state_, h_state_.ptr, 2u * sizeof(int32_t), hipMemcpyHostToDevice,
                           stream));

        auto enqueue_eager = [&]() {
            if (events)
                HIP(hipEventRecord(events->ev_start.handle, stream));
            enqueue_draft_fwd(stream, block_size, splits);
            if (events)
                HIP(hipEventRecord(events->ev_fwd.handle, stream));
            enqueue_draft_head(stream, block_size);
            if (events)
                HIP(hipEventRecord(events->ev_head.handle, stream));
            enqueue_draft_sel(stream, block_size);
            if (events)
                HIP(hipEventRecord(events->ev_sel.handle, stream));
        };

        if (graph_enabled_ && !graph_failed_) {
            GraphSlot &slot = graphs_[bidx][sidx];
            if (!events) {
                if (!slot.full && !capture_graph(stream, slot.full, [&]() {
                        enqueue_draft_fwd(stream, block_size, splits);
                        enqueue_draft_head(stream, block_size);
                        enqueue_draft_sel(stream, block_size);
                    })) {
                    enqueue_eager();
                    return;
                }
                hipError_t lerr = hipGraphLaunch(slot.full, stream);
                if (lerr != hipSuccess) {
                    destroy_graphs();
                    graph_failed_ = true;
                    (void)hipGetLastError();
                    enqueue_eager();
                    return;
                }
                ++graph_replays_;
                return;
            }
            if ((!slot.fwd && !capture_graph(stream, slot.fwd, [&]() {
                     enqueue_draft_fwd(stream, block_size, splits);
                 })) ||
                (!slot.sel && !capture_graph(stream, slot.sel, [&]() {
                     enqueue_draft_sel(stream, block_size);
                 }))) {
                enqueue_eager();
                return;
            }
            HIP(hipEventRecord(events->ev_start.handle, stream));
            hipError_t lerr = hipGraphLaunch(slot.fwd, stream);
            if (lerr == hipSuccess) {
                HIP(hipEventRecord(events->ev_fwd.handle, stream));
                enqueue_draft_head(stream, block_size);
                HIP(hipEventRecord(events->ev_head.handle, stream));
                lerr = hipGraphLaunch(slot.sel, stream);
            }
            if (lerr != hipSuccess) {
                destroy_graphs();
                graph_failed_ = true;
                (void)hipGetLastError();
                enqueue_eager();
                return;
            }
            HIP(hipEventRecord(events->ev_sel.handle, stream));
            ++graph_replays_;
            return;
        }

        enqueue_eager();
    }

    std::vector<int> draft_block(hipStream_t stream, int anchor_token, int block_size,
                                 DFlashTiming *timing = nullptr, DFlashTrace *trace = nullptr) {
        (void)block_index(block_size);
        int slots = block_size - 1;
        if (!trace) {
            DFlashTimingEvents evs;
            draft_block_async(stream, anchor_token, block_size, timing ? &evs : nullptr);
            std::vector<int32_t> h_draft(size_t(slots), 0);
            HIP(hipMemcpyAsync(h_draft.data(), d_draft_out_, size_t(slots) * sizeof(int32_t),
                               hipMemcpyDeviceToHost, stream));
            HIP(hipStreamSynchronize(stream));
            if (timing) {
                auto ms = [](hipEvent_t a, hipEvent_t b) {
                    float v = 0.0f;
                    HIP(hipEventElapsedTime(&v, a, b));
                    return double(v);
                };
                timing->fwd_ms = ms(evs.ev_start.handle, evs.ev_fwd.handle);
                timing->head_ms = ms(evs.ev_fwd.handle, evs.ev_head.handle);
                timing->selector_ms = ms(evs.ev_head.handle, evs.ev_sel.handle);
                timing->total_ms = ms(evs.ev_start.handle, evs.ev_sel.handle);
            }
            return std::vector<int>(h_draft.begin(), h_draft.end());
        }

        Event ev_start, ev_fwd, ev_head, ev_sel;
        if (timing)
            HIP(hipEventRecord(ev_start.handle, stream));

        std::vector<int32_t> h_ids(static_cast<size_t>(block_size), int32_t(kMaskTokenId));
        h_ids[0] = int32_t(anchor_token);
        HIP(hipMemcpyAsync(d_ids_, h_ids.data(), size_t(block_size) * sizeof(int32_t),
                           hipMemcpyHostToDevice, stream));

        hipLaunchKernelGGL(dflash_embed_bf16_kernel, dim3(kHidden / 256, block_size), dim3(256), 0,
                           stream, embed_codes_, embed_meta_, d_ids_, unsigned(kHidden), d_h_);
        trace->block_size = block_size;
        trace->embed = copy_bf16_as_f32(stream, d_h_, size_t(block_size) * kHidden);
        trace->layers.assign(kNumLayers, {});

        float attn_scale = 1.0f / std::sqrt(float(kHeadDim));
        for (int i = 0; i < kNumLayers; ++i) {
            const auto &L = layers_[i];
            hipLaunchKernelGGL(dflash_rmsnorm_bf16_kernel, dim3(block_size), dim3(256), 0, stream,
                               d_h_, L.in_norm, unsigned(kHidden), kRmsEps, d_h_norm_);
            launch_bf16_linear<true>(stream, L.attn_conv_proj, d_h_norm_, kHidden,
                                     unsigned(block_size), kConvProjDim, kHidden, d_conv_proj_,
                                     kConvProjDim);
            hipLaunchKernelGGL(dflash_conv2_bf16_kernel, dim3(kHidden / 256, block_size), dim3(256),
                               0, stream, d_h_norm_, L.attn_conv_base, d_conv_proj_,
                               unsigned(kHidden), 0u, d_conv_out_);

            launch_w4a16_projection<true, kProjectionRows>(
                stream, L.qkv_codes, L.qkv_meta, d_conv_out_, kHidden, unsigned(block_size),
                kQkvDim, kHidden, d_qkv_, kQkvDim);

            hipLaunchKernelGGL(HIP_KERNEL_NAME(dflash_head_norm_rope_bf16_kernel<false>),
                               dim3(kQHeads, block_size), dim3(64), 0, stream, d_qkv_, L.q_norm,
                               unsigned(kQHeads), ctx_len_, kWindow, kRmsEps, kRopeTheta, d_q_,
                               unsigned(kQkvDim));
            hipLaunchKernelGGL(HIP_KERNEL_NAME(dflash_head_norm_rope_bf16_kernel<false>),
                               dim3(kKvHeads, block_size), dim3(64), 0, stream, d_qkv_ + kQDim,
                               L.k_norm, unsigned(kKvHeads), ctx_len_, kWindow, kRmsEps, kRopeTheta,
                               d_k_, unsigned(kQkvDim));

            launch_dflash_attn_bf16(stream, d_q_, L.k_ring, L.v_ring, d_k_,
                                    d_qkv_ + kQDim + kKvDim, ctx_len_, block_size, kWindow,
                                    unsigned(kQHeads), unsigned(kKvHeads), unsigned(kQkvDim),
                                    attn_scale, d_attn_pm_, d_attn_pl_, d_attn_po_, d_attn_);

            launch_w4a16_projection<true, kProjectionRows>(
                stream, L.o_codes, L.o_meta, d_attn_, kQDim, unsigned(block_size), kHidden, kQDim,
                d_delta_, kHidden);
            hipLaunchKernelGGL(dflash_conv2_bf16_kernel, dim3(kHidden / 256, block_size), dim3(256),
                               0, stream, d_delta_, L.attn_conv_base, d_conv_proj_,
                               unsigned(kHidden), 1u, d_conv_out_);
            hipLaunchKernelGGL(dflash_add_bf16_kernel,
                               dim3((size_t(block_size) * kHidden + 255) / 256), dim3(256), 0,
                               stream, d_h_, d_conv_out_, size_t(block_size) * kHidden);

            hipLaunchKernelGGL(dflash_rmsnorm_bf16_kernel, dim3(block_size), dim3(256), 0, stream,
                               d_h_, L.post_attn_norm, unsigned(kHidden), kRmsEps, d_h_norm_);
            launch_bf16_linear<true>(stream, L.mlp_conv_proj, d_h_norm_, kHidden,
                                     unsigned(block_size), kConvProjDim, kHidden, d_conv_proj_,
                                     kConvProjDim);
            hipLaunchKernelGGL(dflash_conv2_bf16_kernel, dim3(kHidden / 256, block_size), dim3(256),
                               0, stream, d_h_norm_, L.mlp_conv_base, d_conv_proj_,
                               unsigned(kHidden), 0u, d_conv_out_);

            launch_w4a16_projection<true, kProjectionRows>(
                stream, L.gu_codes, L.gu_meta, d_conv_out_, kHidden, unsigned(block_size), kGateUp,
                kHidden, d_gate_up_, kGateUp);
            hipLaunchKernelGGL(dflash_swiglu_bf16_kernel, dim3((kInter + 255) / 256, block_size),
                               dim3(256), 0, stream, d_gate_up_, unsigned(kInter), d_swiglu_);
            launch_w4a16_projection<true, kProjectionRows>(
                stream, L.dn_codes, L.dn_meta, d_swiglu_, kInter, unsigned(block_size), kHidden,
                kInter, d_delta_, kHidden);
            hipLaunchKernelGGL(dflash_conv2_bf16_kernel, dim3(kHidden / 256, block_size), dim3(256),
                               0, stream, d_delta_, L.mlp_conv_base, d_conv_proj_,
                               unsigned(kHidden), 1u, d_conv_out_);
            hipLaunchKernelGGL(dflash_add_bf16_kernel,
                               dim3((size_t(block_size) * kHidden + 255) / 256), dim3(256), 0,
                               stream, d_h_, d_conv_out_, size_t(block_size) * kHidden);

            trace->layers[size_t(i)] = copy_bf16_as_f32(stream, d_h_, size_t(block_size) * kHidden);
        }

        hipLaunchKernelGGL(dflash_rmsnorm_bf16_kernel, dim3(block_size), dim3(256), 0, stream, d_h_,
                           final_norm_, unsigned(kHidden), kRmsEps, d_h_norm_);
        if (timing)
            HIP(hipEventRecord(ev_fwd.handle, stream));
        trace->final_norm = copy_bf16_as_f32(stream, d_h_norm_, size_t(block_size) * kHidden);

        const uint16_t *pred_h = d_h_norm_ + kHidden;
        launch_w4a16_projection<false, kProjectionRows>(
            stream, lm_head_codes_, lm_head_meta_, pred_h, kHidden, unsigned(slots), kVocab,
            kHidden, d_logits_, kVocab);
        if (timing)
            HIP(hipEventRecord(ev_head.handle, stream));

        launch_bf16_linear<true>(stream, sel_proj_, pred_h, kHidden, unsigned(slots), kSelectorRank,
                                 kHidden, d_h_sel_, kSelectorRank);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(dflash_topk_stage1_kernel<kSelectorTopK>),
                           dim3(kTopkChunks, slots), dim3(256), 0, stream, d_logits_,
                           unsigned(kVocab), d_topk_vals_, d_topk_ids_);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(dflash_topk_stage2_merge_kernel<kSelectorTopK>),
                           dim3(slots), dim3(256), 0, stream, d_topk_vals_, d_topk_ids_,
                           unsigned(kTopkChunks), d_unary_logits_, d_cand_ids_);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(dflash_selector_walk_kernel<kSelectorTopK>),
                           dim3(1), dim3(256), 0, stream, d_cand_ids_, d_unary_logits_,
                           unsigned(slots), int32_t(anchor_token), d_h_sel_, sel_pred_, sel_succ_,
                           unsigned(kSelectorRank), d_draft_out_);
        if (timing)
            HIP(hipEventRecord(ev_sel.handle, stream));

        std::vector<int32_t> h_draft(size_t(slots), 0);
        HIP(hipMemcpyAsync(h_draft.data(), d_draft_out_, size_t(slots) * sizeof(int32_t),
                           hipMemcpyDeviceToHost, stream));
        HIP(hipStreamSynchronize(stream));

        if (timing) {
            auto ms = [](hipEvent_t a, hipEvent_t b) {
                float v = 0.0f;
                HIP(hipEventElapsedTime(&v, a, b));
                return double(v);
            };
            timing->fwd_ms = ms(ev_start.handle, ev_fwd.handle);
            timing->head_ms = ms(ev_fwd.handle, ev_head.handle);
            timing->selector_ms = ms(ev_head.handle, ev_sel.handle);
            timing->total_ms = ms(ev_start.handle, ev_sel.handle);
        }

        std::vector<int> out(h_draft.begin(), h_draft.end());
        trace->logits.resize(size_t(slots) * kVocab);
        HIP(hipMemcpy(trace->logits.data(), d_logits_, trace->logits.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
        trace->cand_ids.resize(size_t(slots) * kSelectorTopK);
        HIP(hipMemcpy(trace->cand_ids.data(), d_cand_ids_,
                      trace->cand_ids.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
        trace->unary_logits.resize(size_t(slots) * kSelectorTopK);
        HIP(hipMemcpy(trace->unary_logits.data(), d_unary_logits_,
                      trace->unary_logits.size() * sizeof(float), hipMemcpyDeviceToHost));
        trace->drafts = out;
        return out;
    }

private:
    struct Layer {
        const uint16_t *in_norm = nullptr;
        const uint16_t *post_attn_norm = nullptr;
        const uint16_t *attn_conv_base = nullptr;
        const uint16_t *attn_conv_proj = nullptr;
        const uint16_t *mlp_conv_base = nullptr;
        const uint16_t *mlp_conv_proj = nullptr;
        const uint16_t *q_norm = nullptr;
        const uint16_t *k_norm = nullptr;
        const uint32_t *qkv_codes = nullptr;
        const Params *qkv_meta = nullptr;
        const uint32_t *o_codes = nullptr;
        const Params *o_meta = nullptr;
        const uint32_t *gu_codes = nullptr;
        const Params *gu_meta = nullptr;
        const uint32_t *dn_codes = nullptr;
        const Params *dn_meta = nullptr;
        uint16_t *k_ring = nullptr;
        uint16_t *v_ring = nullptr;
    };

    const uint32_t *embed_codes_ = nullptr;
    const Params *embed_meta_ = nullptr;
    const uint32_t *lm_head_codes_ = nullptr;
    const Params *lm_head_meta_ = nullptr;

    const uint32_t *fc_codes_ = nullptr;
    const Params *fc_meta_ = nullptr;
    const uint16_t *hidden_norm_ = nullptr;
    const uint16_t *final_norm_ = nullptr;
    const uint16_t *sel_proj_ = nullptr;
    const uint16_t *sel_pred_ = nullptr;
    const uint16_t *sel_succ_ = nullptr;
    Layer layers_[kNumLayers]{};

    struct GraphSlot {
        hipGraphExec_t full = nullptr;
        hipGraphExec_t fwd = nullptr;
        hipGraphExec_t sel = nullptr;
    };

    Buffer d_weights_;
    Buffer d_kv_cache_;
    Buffer d_scratch_;
    PinnedBuffer h_state_;
    GraphSlot graphs_[3][3]{};
    bool graph_enabled_ = true;
    bool graph_failed_ = false;
    int graph_captures_ = 0;
    int graph_replays_ = 0;
    size_t weights_bytes_ = 0;
    size_t kv_bytes_ = 0;
    size_t scratch_bytes_ = 0;
    int ctx_len_ = 0;

    static int block_index(int block_size) {
        if (block_size == 4)
            return 0;
        if (block_size == 8)
            return 1;
        if (block_size == 16)
            return 2;
        throw std::invalid_argument("draft block_size must be 4, 8, or 16");
    }

    static int split_index(int splits) {
        if (splits == 1)
            return 0;
        if (splits == 8)
            return 1;
        return 2;
    }

    void destroy_graphs() {
        for (int b = 0; b < 3; ++b) {
            for (int s = 0; s < 3; ++s) {
                auto &g = graphs_[b][s];
                if (g.full) {
                    (void)hipGraphExecDestroy(g.full);
                    g.full = nullptr;
                }
                if (g.fwd) {
                    (void)hipGraphExecDestroy(g.fwd);
                    g.fwd = nullptr;
                }
                if (g.sel) {
                    (void)hipGraphExecDestroy(g.sel);
                    g.sel = nullptr;
                }
            }
        }
    }

    template <typename Fn>
    bool capture_graph(hipStream_t stream, hipGraphExec_t &slot_exec, Fn &&enqueue_fn) {
        hipGraph_t graph = nullptr;
        hipError_t err = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
        if (err == hipSuccess) {
            enqueue_fn();
            err = hipStreamEndCapture(stream, &graph);
        }
        if (err == hipSuccess && graph != nullptr) {
            err = hipGraphInstantiate(&slot_exec, graph, nullptr, nullptr, 0);
            (void)hipGraphDestroy(graph);
            graph = nullptr;
        } else if (graph != nullptr) {
            (void)hipGraphDestroy(graph);
            graph = nullptr;
        }
        if (err != hipSuccess || !slot_exec) {
            destroy_graphs();
            graph_failed_ = true;
            (void)hipGetLastError();
            return false;
        }
        ++graph_captures_;
        return true;
    }

    void enqueue_draft_fwd(hipStream_t stream, int block_size, int splits) {
        const int32_t *d_anchor = d_state_;
        const int32_t *d_ctx_pos = d_state_ + 1;
        hipLaunchKernelGGL(dflash_prepare_draft_ids_kernel, dim3(1), dim3(64), 0, stream, d_anchor,
                           int32_t(kMaskTokenId), block_size, d_ids_);
        hipLaunchKernelGGL(dflash_embed_bf16_kernel, dim3(kHidden / 256, block_size), dim3(256), 0,
                           stream, embed_codes_, embed_meta_, d_ids_, unsigned(kHidden), d_h_);

        float attn_scale = 1.0f / std::sqrt(float(kHeadDim));
        for (int i = 0; i < kNumLayers; ++i) {
            const auto &L = layers_[i];
            hipLaunchKernelGGL(dflash_rmsnorm_bf16_kernel, dim3(block_size), dim3(256), 0, stream,
                               d_h_, L.in_norm, unsigned(kHidden), kRmsEps, d_h_norm_);
            launch_bf16_linear<true>(stream, L.attn_conv_proj, d_h_norm_, kHidden,
                                     unsigned(block_size), kConvProjDim, kHidden, d_conv_proj_,
                                     kConvProjDim);
            hipLaunchKernelGGL(dflash_conv2_bf16_kernel, dim3(kHidden / 256, block_size), dim3(256),
                               0, stream, d_h_norm_, L.attn_conv_base, d_conv_proj_,
                               unsigned(kHidden), 0u, d_conv_out_);

            launch_w4a16_projection<true, kProjectionRows, true>(
                stream, L.qkv_codes, L.qkv_meta, d_conv_out_, kHidden, unsigned(block_size),
                kQkvDim, kHidden, d_qkv_, kQkvDim);

            hipLaunchKernelGGL(HIP_KERNEL_NAME(dflash_head_norm_rope_bf16_kernel<false>),
                               dim3(kQHeads, block_size), dim3(64), 0, stream, d_qkv_, L.q_norm,
                               unsigned(kQHeads), 0, kWindow, kRmsEps, kRopeTheta, d_q_,
                               unsigned(kQkvDim), d_ctx_pos);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(dflash_head_norm_rope_bf16_kernel<false>),
                               dim3(kKvHeads, block_size), dim3(64), 0, stream, d_qkv_ + kQDim,
                               L.k_norm, unsigned(kKvHeads), 0, kWindow, kRmsEps, kRopeTheta, d_k_,
                               unsigned(kQkvDim), d_ctx_pos);

            launch_dflash_attn_bf16(stream, d_q_, L.k_ring, L.v_ring, d_k_,
                                    d_qkv_ + kQDim + kKvDim, 0, block_size, kWindow,
                                    unsigned(kQHeads), unsigned(kKvHeads), unsigned(kQkvDim),
                                    attn_scale, d_attn_pm_, d_attn_pl_, d_attn_po_, d_attn_,
                                    d_ctx_pos, splits);

            launch_w4a16_projection<true, kProjectionRows, true>(
                stream, L.o_codes, L.o_meta, d_attn_, kQDim, unsigned(block_size), kHidden, kQDim,
                d_delta_, kHidden);
            hipLaunchKernelGGL(dflash_conv2_bf16_kernel, dim3(kHidden / 256, block_size), dim3(256),
                               0, stream, d_delta_, L.attn_conv_base, d_conv_proj_,
                               unsigned(kHidden), 1u, d_conv_out_);
            hipLaunchKernelGGL(dflash_add_bf16_kernel,
                               dim3((size_t(block_size) * kHidden + 255) / 256), dim3(256), 0,
                               stream, d_h_, d_conv_out_, size_t(block_size) * kHidden);

            hipLaunchKernelGGL(dflash_rmsnorm_bf16_kernel, dim3(block_size), dim3(256), 0, stream,
                               d_h_, L.post_attn_norm, unsigned(kHidden), kRmsEps, d_h_norm_);
            launch_bf16_linear<true>(stream, L.mlp_conv_proj, d_h_norm_, kHidden,
                                     unsigned(block_size), kConvProjDim, kHidden, d_conv_proj_,
                                     kConvProjDim);
            hipLaunchKernelGGL(dflash_conv2_bf16_kernel, dim3(kHidden / 256, block_size), dim3(256),
                               0, stream, d_h_norm_, L.mlp_conv_base, d_conv_proj_,
                               unsigned(kHidden), 0u, d_conv_out_);

            launch_w4a16_projection<true, kProjectionRows, true>(
                stream, L.gu_codes, L.gu_meta, d_conv_out_, kHidden, unsigned(block_size), kGateUp,
                kHidden, d_gate_up_, kGateUp);
            hipLaunchKernelGGL(dflash_swiglu_bf16_kernel, dim3((kInter + 255) / 256, block_size),
                               dim3(256), 0, stream, d_gate_up_, unsigned(kInter), d_swiglu_);
            launch_w4a16_projection<true, kProjectionRows, true>(
                stream, L.dn_codes, L.dn_meta, d_swiglu_, kInter, unsigned(block_size), kHidden,
                kInter, d_delta_, kHidden);
            hipLaunchKernelGGL(dflash_conv2_bf16_kernel, dim3(kHidden / 256, block_size), dim3(256),
                               0, stream, d_delta_, L.mlp_conv_base, d_conv_proj_,
                               unsigned(kHidden), 1u, d_conv_out_);
            hipLaunchKernelGGL(dflash_add_bf16_kernel,
                               dim3((size_t(block_size) * kHidden + 255) / 256), dim3(256), 0,
                               stream, d_h_, d_conv_out_, size_t(block_size) * kHidden);
        }

        hipLaunchKernelGGL(dflash_rmsnorm_bf16_kernel, dim3(block_size), dim3(256), 0, stream, d_h_,
                           final_norm_, unsigned(kHidden), kRmsEps, d_h_norm_);
    }

    void enqueue_draft_head(hipStream_t stream, int block_size) {
        int slots = block_size - 1;
        const uint16_t *pred_h = d_h_norm_ + kHidden;
        launch_w4a16_projection<false, kProjectionRows, true>(
            stream, lm_head_codes_, lm_head_meta_, pred_h, kHidden, unsigned(slots), kVocab,
            kHidden, d_logits_, kVocab);
    }

    void enqueue_draft_sel(hipStream_t stream, int block_size) {
        int slots = block_size - 1;
        const uint16_t *pred_h = d_h_norm_ + kHidden;
        launch_bf16_linear<true>(stream, sel_proj_, pred_h, kHidden, unsigned(slots), kSelectorRank,
                                 kHidden, d_h_sel_, kSelectorRank);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(dflash_topk_stage1_kernel<kSelectorTopK>),
                           dim3(kTopkChunks, slots), dim3(256), 0, stream, d_logits_,
                           unsigned(kVocab), d_topk_vals_, d_topk_ids_);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(dflash_topk_stage2_merge_kernel<kSelectorTopK>),
                           dim3(slots), dim3(256), 0, stream, d_topk_vals_, d_topk_ids_,
                           unsigned(kTopkChunks), d_unary_logits_, d_cand_ids_);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(dflash_selector_walk_kernel<kSelectorTopK>),
                           dim3(1), dim3(256), 0, stream, d_cand_ids_, d_unary_logits_,
                           unsigned(slots), int32_t(0), d_h_sel_, sel_pred_, sel_succ_,
                           unsigned(kSelectorRank), d_draft_out_, d_state_);
    }

    uint16_t *d_h_ = nullptr;
    uint16_t *d_ctx_h_ = nullptr;
    uint16_t *d_h_norm_ = nullptr;
    uint16_t *d_delta_ = nullptr;
    uint16_t *d_conv_proj_ = nullptr;
    uint16_t *d_conv_out_ = nullptr;
    uint16_t *d_qkv_ = nullptr;
    uint16_t *d_q_ = nullptr;
    uint16_t *d_k_ = nullptr;
    uint16_t *d_attn_ = nullptr;
    float *d_attn_pm_ = nullptr;
    float *d_attn_pl_ = nullptr;
    float *d_attn_po_ = nullptr;
    uint16_t *d_gate_up_ = nullptr;
    uint16_t *d_swiglu_ = nullptr;
    float *d_logits_ = nullptr;
    uint16_t *d_h_sel_ = nullptr;
    float *d_topk_vals_ = nullptr;
    int32_t *d_topk_ids_ = nullptr;
    int32_t *d_cand_ids_ = nullptr;
    float *d_unary_logits_ = nullptr;
    int32_t *d_ids_ = nullptr;
    int32_t *d_draft_out_ = nullptr;
    int32_t *d_state_ = nullptr;

    void allocate_scratch() {
        size_t off = 0;
        auto align_up = [](size_t v) { return (v + 255u) & ~size_t(255u); };
        auto alloc = [&](size_t bytes) -> size_t {
            off = align_up(off);
            size_t cur = off;
            off += bytes;
            return cur;
        };
        size_t o_h = alloc(size_t(kCommitBatch) * kHidden * sizeof(uint16_t));
        size_t o_ctx_h = alloc(size_t(kCommitBatch) * kHidden * sizeof(uint16_t));
        size_t o_h_norm = alloc(size_t(kMaxBlock) * kHidden * sizeof(uint16_t));
        size_t o_delta = alloc(size_t(kMaxBlock) * kHidden * sizeof(uint16_t));
        size_t o_cproj = alloc(size_t(kMaxBlock) * kConvProjDim * sizeof(uint16_t));
        size_t o_cout = alloc(size_t(kMaxBlock) * kHidden * sizeof(uint16_t));
        size_t o_qkv = alloc(std::max(size_t(kMaxBlock) * kQkvDim,
                                      size_t(kCommitBatch) * 2u * kKvDim) *
                             sizeof(uint16_t));
        size_t o_q = alloc(size_t(kMaxBlock) * kQDim * sizeof(uint16_t));
        size_t o_k = alloc(size_t(kMaxBlock) * kKvDim * sizeof(uint16_t));
        size_t o_attn = alloc(size_t(kMaxBlock) * kQDim * sizeof(uint16_t));
        size_t attn_splits_total = size_t(kMaxBlock) * kQHeads * kAttnMaxSplits;
        size_t o_attn_pm = alloc(attn_splits_total * sizeof(float));
        size_t o_attn_pl = alloc(attn_splits_total * sizeof(float));
        size_t o_attn_po = alloc(attn_splits_total * kHeadDim * sizeof(float));
        size_t o_gu = alloc(size_t(kMaxBlock) * kGateUp * sizeof(uint16_t));
        size_t o_swiglu = alloc(size_t(kMaxBlock) * kInter * sizeof(uint16_t));
        size_t o_logits = alloc(size_t(kMaxBlock - 1) * kVocab * sizeof(float));
        size_t o_hsel = alloc(size_t(kMaxBlock - 1) * kSelectorRank * sizeof(uint16_t));
        size_t o_tv = alloc(size_t(kMaxBlock - 1) * kTopkChunks * kSelectorTopK * sizeof(float));
        size_t o_ti = alloc(size_t(kMaxBlock - 1) * kTopkChunks * kSelectorTopK * sizeof(int32_t));
        size_t o_cids = alloc(size_t(kMaxBlock - 1) * kSelectorTopK * sizeof(int32_t));
        size_t o_ul = alloc(size_t(kMaxBlock - 1) * kSelectorTopK * sizeof(float));
        size_t o_ids = alloc(size_t(kMaxBlock) * sizeof(int32_t));
        size_t o_dout = alloc(size_t(kMaxBlock - 1) * sizeof(int32_t));
        size_t o_state = alloc(2u * sizeof(int32_t));

        scratch_bytes_ = align_up(off);
        d_scratch_.allocate(scratch_bytes_);
        auto *base = static_cast<uint8_t *>(d_scratch_.ptr);
        auto ptr = [&](size_t offset) { return base + offset; };
        d_h_ = reinterpret_cast<uint16_t *>(ptr(o_h));
        d_ctx_h_ = reinterpret_cast<uint16_t *>(ptr(o_ctx_h));
        d_h_norm_ = reinterpret_cast<uint16_t *>(ptr(o_h_norm));
        d_delta_ = reinterpret_cast<uint16_t *>(ptr(o_delta));
        d_conv_proj_ = reinterpret_cast<uint16_t *>(ptr(o_cproj));
        d_conv_out_ = reinterpret_cast<uint16_t *>(ptr(o_cout));
        d_qkv_ = reinterpret_cast<uint16_t *>(ptr(o_qkv));
        d_q_ = reinterpret_cast<uint16_t *>(ptr(o_q));
        d_k_ = reinterpret_cast<uint16_t *>(ptr(o_k));
        d_attn_ = reinterpret_cast<uint16_t *>(ptr(o_attn));
        d_attn_pm_ = reinterpret_cast<float *>(ptr(o_attn_pm));
        d_attn_pl_ = reinterpret_cast<float *>(ptr(o_attn_pl));
        d_attn_po_ = reinterpret_cast<float *>(ptr(o_attn_po));
        d_gate_up_ = reinterpret_cast<uint16_t *>(ptr(o_gu));
        d_swiglu_ = reinterpret_cast<uint16_t *>(ptr(o_swiglu));
        d_logits_ = reinterpret_cast<float *>(ptr(o_logits));
        d_h_sel_ = reinterpret_cast<uint16_t *>(ptr(o_hsel));
        d_topk_vals_ = reinterpret_cast<float *>(ptr(o_tv));
        d_topk_ids_ = reinterpret_cast<int32_t *>(ptr(o_ti));
        d_cand_ids_ = reinterpret_cast<int32_t *>(ptr(o_cids));
        d_unary_logits_ = reinterpret_cast<float *>(ptr(o_ul));
        d_ids_ = reinterpret_cast<int32_t *>(ptr(o_ids));
        d_draft_out_ = reinterpret_cast<int32_t *>(ptr(o_dout));
        d_state_ = reinterpret_cast<int32_t *>(ptr(o_state));
    }

    static std::vector<float> copy_bf16_as_f32(hipStream_t stream, const uint16_t *dev_bf16,
                                                size_t count) {
        std::vector<uint16_t> raw(count);
        HIP(hipMemcpyAsync(raw.data(), dev_bf16, count * sizeof(uint16_t), hipMemcpyDeviceToHost,
                           stream));
        HIP(hipStreamSynchronize(stream));
        std::vector<float> out(count);
        for (size_t i = 0; i < count; ++i)
            out[i] = host_bf16_to_f32(raw[i]);
        return out;
    }
};

} // namespace muse
