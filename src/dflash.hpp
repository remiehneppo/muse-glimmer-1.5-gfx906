#pragma once
#include "container.hpp"
#include "device.hpp"
#include "dflash_kernels.hpp"
#include "hip_bench.hpp"
#include "layer_trace.hpp"
#include "hip_graph_slot.hpp"
#include "weight_upload.hpp"
#include <algorithm>
#include <cmath>
#include <span>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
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
                  bool verify_tensor_sha = true, int batch_slots = 1)
        : embed_codes_(target_embed_codes), embed_meta_(target_embed_meta),
          lm_head_codes_(target_lm_head_codes), lm_head_meta_(target_lm_head_meta) {
        if (batch_slots < 1 || batch_slots > 8)
            throw std::invalid_argument("invalid assistant slot count");
        slots_.resize(size_t(batch_slots));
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
        std::vector<WeightUpload> uploads;
        uploads.reserve(items.size());
        for (const auto &it : items) {
            if (it.ptr_slot)
                *it.ptr_slot = w_base + it.dev_off;
            uploads.push_back(WeightUpload{it.entry, it.dev_off});
        }
        upload_weights(cnt, uploads, w_base, stream, verify_tensor_sha);

        constexpr size_t kRepackScratchBytes = 16u * 1024u * 1024u;
        Buffer d_repack_scratch;
        d_repack_scratch.allocate(kRepackScratchBytes);
        for (const auto &rp : repacks) {
            HIP(repack_w4_projection(stream, reinterpret_cast<uint32_t *>(w_base + rp.codes_off),
                                     reinterpret_cast<Params *>(w_base + rp.meta_off), rp.n,
                                     rp.k, d_repack_scratch.ptr, kRepackScratchBytes));
        }
        HIP(hipStreamSynchronize(stream));

        // Allocate SWA-2048 BF16 KV ring cache (40 MB total).
        size_t ring_elems = size_t(kWindow) * kKvDim;
        kv_bytes_ = size_t(kNumLayers) * 2u * ring_elems * sizeof(uint16_t);
        d_kv_cache_.allocate(kv_bytes_ * slots_.size());
        bind_slot(0);

        allocate_scratch();
        hipLaunchKernelGGL(dflash_init_rope_freq, dim3(1), dim3(64), 0, stream, d_rope_freq_,
                           kRopeTheta);
        h_state_.allocate(slots_.size() * 2u * sizeof(int32_t));
        HIP(hipStreamSynchronize(stream));
    }

    DFlashDrafter(const DFlashDrafter &) = delete;
    DFlashDrafter &operator=(const DFlashDrafter &) = delete;
    ~DFlashDrafter() = default;

    void reset() { slots_[active_slot_].ctx_len = 0; }
    int ctx_len() const { return slots_[active_slot_].ctx_len; }
    void set_ctx_len(int n) {
        if (n < 0)
            throw std::invalid_argument("assistant ctx_len must be non-negative");
        slots_[active_slot_].ctx_len = n;
    }
    void bind_slot(int id) {
        if (id < 0 || size_t(id) >= slots_.size())
            throw std::out_of_range("invalid assistant slot");
        active_slot_ = size_t(id);
        auto *base = static_cast<uint16_t *>(kv_cache_dev());
        constexpr size_t plane = size_t(kWindow) * kKvDim;
        for (int i = 0; i < kNumLayers; ++i) {
            layers_[i].k_ring = base + size_t(i) * 2u * plane;
            layers_[i].v_ring = layers_[i].k_ring + plane;
        }
    }
    void *kv_cache_dev() { return d_kv_cache_.as<char>() + active_slot_ * kv_bytes_; }
    const void *kv_cache_dev() const { return d_kv_cache_.as<char>() + active_slot_ * kv_bytes_; }
    size_t kv_cache_bytes() const { return kv_bytes_; }
    std::string revision() const { return kAssistantRevision; }
    size_t vram_bytes() const { return weights_bytes_ + kv_bytes_ * slots_.size() + scratch_bytes_; }
    SpecSamples *samples() { return d_samples_ + active_slot_; }
    const int32_t *draft_out_dev() const { return draft_result(); }
    int graph_captures() const { return slots_[active_slot_].graph_captures_; }
    int graph_replays() const { return slots_[active_slot_].graph_replays_; }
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
            LayerTrace timing(stream, "draft_commit", slots_[active_slot_].ctx_len, batch, kNumLayers);
            for (int i = 0; i < kNumLayers; ++i) {
                const auto &L = layers_[i];
                const uint32_t *kv_codes = L.qkv_codes + size_t(kQDim) * kGroupsHidden * 32u;
                const Params *kv_meta = L.qkv_meta + size_t(kQDim) * kGroupsHidden;
                launch_w4a16_projection<true, kProjectionRows>(
                    stream, kv_codes, kv_meta, d_ctx_h_, kHidden, unsigned(batch), 2u * kKvDim,
                    kHidden, d_qkv_, 2u * kKvDim);
                hipLaunchKernelGGL(HIP_KERNEL_NAME(dflash_head_norm_rope_bf16_kernel<true>),
                                   dim3(kKvHeads, batch), dim3(64), 0, stream, d_qkv_, L.k_norm,
                                   unsigned(kKvHeads), slots_[active_slot_].ctx_len, kWindow, kRmsEps, kRopeTheta,
                                   L.k_ring, unsigned(2 * kKvDim), nullptr, d_rope_freq_);
                hipLaunchKernelGGL(dflash_commit_v_ring_bf16_kernel, dim3(kKvHeads, batch),
                                   dim3(64), 0, stream, d_qkv_ + kKvDim, unsigned(kKvHeads),
                                   slots_[active_slot_].ctx_len, kWindow, L.v_ring, unsigned(2 * kKvDim));
                timing.completed(i);
            }
            timing.finish();
            slots_[active_slot_].ctx_len += batch;
        }

        if (elapsed_ms) {
            HIP(hipEventRecord(e1.handle, stream));
            HIP(hipEventSynchronize(e1.handle));
            float ms = 0.0f;
            HIP(hipEventElapsedTime(&ms, e0.handle, e1.handle));
            *elapsed_ms = double(ms);
        }
    }

    // Keep attention and convolutions local to each proposal. The normalized
    // hidden rows survive the ticket rotation in their slot's verify storage.
    void prepare_head(hipStream_t stream, int anchor, int block, uint16_t *dst) {
        const int splits = dflash_attn_splits(std::min(ctx_len(), kWindow) + block);
        auto *hs = h_state_.as<int32_t>() + active_slot_ * 2u;
        hs[0] = anchor;
        hs[1] = ctx_len();
        HIP(hipMemcpyAsync(d_state_, hs, 2 * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        auto body = [&] { enqueue_draft_fwd(stream, block, splits); };
        auto &slot = slots_[active_slot_];
        auto &graph = slot.graphs[block_index(block)][split_index(splits)].fwd;
        if (!graph_enabled_ || graph_failed_ || InferenceTrace::current) {
            body();
        } else if ((!graph.valid() && !capture_graph(stream, graph, body)) || !graph.launch(stream)) {
            graph_failed_ = true;
            body();
        } else {
            ++slot.graph_replays_;
        }
        HIP(hipMemcpyAsync(dst, d_h_norm_ + kHidden, size_t(block - 1) * kHidden * sizeof(uint16_t),
                           hipMemcpyDeviceToDevice, stream));
    }

    struct Head {
        int slot, anchor, block;
        bool probabilistic;
        const uint16_t *hidden;
        int32_t *verify_ids;
        bool packed = false;
    };

    void project_heads(hipStream_t stream, std::span<Head *> heads) {
        // The existing head scratch fits 15 real rows. Split bigger groups
        // on proposal boundaries so no selector shares another slot's logits.
        while (!heads.empty()) {
            size_t count = 0;
            int rows = 0;
            for (auto *h : heads) {
                if (rows + h->block > kMaxBlock) break;
                HIP(hipMemcpyAsync(d_h_norm_ + (rows + 1) * kHidden, h->hidden,
                                   size_t(h->block - 1) * kHidden * sizeof(uint16_t),
                                   hipMemcpyDeviceToDevice, stream));
                rows += h->block - 1;
                ++count;
            }
            if (!count) throw std::invalid_argument("oversized DFlash head");
            enqueue_draft_head(stream, rows + 1);
            int first = 0;
            for (auto *h : heads.first(count)) {
                enqueue_draft_sel(stream, h->block, h->anchor, nullptr, h->probabilistic, first, h->slot);
                hipLaunchKernelGGL(dflash_pack_verify_ids_kernel, dim3(1), dim3(64), 0,
                                   stream, h->anchor, d_draft_out_ + h->slot * (kMaxBlock - 1),
                                   h->block, h->verify_ids);
                h->packed = count > 1;
                first += h->block - 1;
            }
            heads = heads.subspan(count);
        }
    }

    void draft_block_async(hipStream_t stream, int anchor_token, int block_size,
                           DFlashTimingEvents *events = nullptr, bool probabilistic = false) {
        int bidx = block_index(block_size);
        int ctx_count = std::min(slots_[active_slot_].ctx_len, kWindow);
        int splits = dflash_attn_splits(ctx_count + block_size);
        int sidx = split_index(splits);

        auto *hs = h_state_.as<int32_t>() + active_slot_ * 2u;
        hs[0] = int32_t(anchor_token);
        hs[1] = int32_t(slots_[active_slot_].ctx_len);
        HIP(hipMemcpyAsync(d_state_, hs, 2u * sizeof(int32_t), hipMemcpyHostToDevice,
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
            enqueue_draft_sel(stream, block_size, 0, d_state_, probabilistic);
            if (events)
                HIP(hipEventRecord(events->ev_sel.handle, stream));
        };

        if (graph_enabled_ && !graph_failed_ && !InferenceTrace::current) {
            GraphSlot &slot = slots_[active_slot_].graphs[bidx][sidx + (probabilistic ? 3 : 0)];
            if (!events) {
                if (!slot.full.valid() && !capture_graph(stream, slot.full, [&]() {
                        enqueue_draft_fwd(stream, block_size, splits);
                        enqueue_draft_head(stream, block_size);
                        enqueue_draft_sel(stream, block_size, 0, d_state_, probabilistic);
                    })) {
                    enqueue_eager();
                    return;
                }
                if (!slot.full.launch(stream)) {
                    destroy_graphs();
                    graph_failed_ = true;
                    enqueue_eager();
                    return;
                }
                ++slots_[active_slot_].graph_replays_;
                return;
            }
            if ((!slot.fwd.valid() && !capture_graph(stream, slot.fwd, [&]() {
                     enqueue_draft_fwd(stream, block_size, splits);
                 })) ||
                (!slot.sel.valid() && !capture_graph(stream, slot.sel, [&]() {
                     enqueue_draft_sel(stream, block_size, 0, d_state_, probabilistic);
                 }))) {
                enqueue_eager();
                return;
            }
            HIP(hipEventRecord(events->ev_start.handle, stream));
            bool ok = slot.fwd.launch(stream);
            if (ok) {
                HIP(hipEventRecord(events->ev_fwd.handle, stream));
                enqueue_draft_head(stream, block_size);
                HIP(hipEventRecord(events->ev_head.handle, stream));
                ok = slot.sel.launch(stream);
            }
            if (!ok) {
                destroy_graphs();
                graph_failed_ = true;
                enqueue_eager();
                return;
            }
            HIP(hipEventRecord(events->ev_sel.handle, stream));
            ++slots_[active_slot_].graph_replays_;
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
            HIP(hipMemcpyAsync(h_draft.data(), draft_result(), size_t(slots) * sizeof(int32_t),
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

        trace->block_size = block_size;
        trace->layers.assign(kNumLayers, {});
        enqueue_draft_body<false>(
            stream, block_size, slots_[active_slot_].ctx_len, nullptr, 0,
            [&]() { trace->embed = copy_bf16_as_f32(stream, d_h_, size_t(block_size) * kHidden); },
            [&](int i) {
                trace->layers[size_t(i)] =
                    copy_bf16_as_f32(stream, d_h_, size_t(block_size) * kHidden);
            });
        if (timing)
            HIP(hipEventRecord(ev_fwd.handle, stream));
        trace->final_norm = copy_bf16_as_f32(stream, d_h_norm_, size_t(block_size) * kHidden);

        enqueue_draft_head<false>(stream, block_size);
        if (timing)
            HIP(hipEventRecord(ev_head.handle, stream));

        enqueue_draft_sel(stream, block_size, int32_t(anchor_token), nullptr);
        if (timing)
            HIP(hipEventRecord(ev_sel.handle, stream));

        std::vector<int32_t> h_draft(size_t(slots), 0);
        HIP(hipMemcpyAsync(h_draft.data(), draft_result(), size_t(slots) * sizeof(int32_t),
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
        HipGraphSlot full;
        HipGraphSlot fwd;
        HipGraphSlot sel;
    };

    Buffer d_weights_;
    Buffer d_kv_cache_;
    Buffer d_scratch_;
    PinnedBuffer h_state_;
    struct Slot {
        int ctx_len = 0;
        GraphSlot graphs[3][6]{};
        int graph_captures_ = 0;
        int graph_replays_ = 0;
    };
    std::vector<Slot> slots_;
    size_t active_slot_ = 0;
    bool graph_enabled_ = true;
    bool graph_failed_ = false;
    size_t weights_bytes_ = 0;
    size_t kv_bytes_ = 0;
    size_t scratch_bytes_ = 0;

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
        for (auto &slot : slots_)
            for (auto &row : slot.graphs)
                for (auto &g : row) {
                    g.full.reset();
                    g.fwd.reset();
                    g.sel.reset();
                }
    }

    template <typename Fn>
    bool capture_graph(hipStream_t stream, HipGraphSlot &slot_exec, Fn &&enqueue_fn) {
        if (!slot_exec.capture(stream, std::forward<Fn>(enqueue_fn))) {
            destroy_graphs();
            graph_failed_ = true;
            return false;
        }
        ++slots_[active_slot_].graph_captures_;
        return true;
    }

    template <bool FastF16Dequant, typename EmbedHook = std::nullptr_t,
              typename LayerHook = std::nullptr_t>
    void enqueue_draft_body(hipStream_t stream, int block_size, int host_ctx_len,
                            const int32_t *d_ctx_pos, int forced_splits,
                            EmbedHook &&on_embed = nullptr, LayerHook &&on_layer = nullptr) {
        if (d_ctx_pos != nullptr) {
            hipLaunchKernelGGL(dflash_prepare_draft_ids_kernel, dim3(1), dim3(64), 0, stream,
                               d_state_, int32_t(kMaskTokenId), block_size, d_ids_);
        }
        hipLaunchKernelGGL(dflash_embed_bf16_kernel, dim3(kHidden / 256, block_size), dim3(256), 0,
                           stream, embed_codes_, embed_meta_, d_ids_, unsigned(kHidden), d_h_);
        if constexpr (!std::is_same_v<std::decay_t<EmbedHook>, std::nullptr_t>)
            on_embed();

        float attn_scale = 1.0f / std::sqrt(float(kHeadDim));
        LayerTrace timing(stream, "draft", slots_[active_slot_].ctx_len, block_size, kNumLayers);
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

            launch_w4a16_projection<true, kProjectionRows, FastF16Dequant>(
                stream, L.qkv_codes, L.qkv_meta, d_conv_out_, kHidden, unsigned(block_size),
                kQkvDim, kHidden, d_qkv_, kQkvDim);

            hipLaunchKernelGGL(HIP_KERNEL_NAME(dflash_head_norm_rope_bf16_kernel<false>),
                               dim3(kQHeads, block_size), dim3(64), 0, stream, d_qkv_, L.q_norm,
                               unsigned(kQHeads), host_ctx_len, kWindow, kRmsEps, kRopeTheta, d_q_,
                               unsigned(kQkvDim), d_ctx_pos, d_rope_freq_);
            hipLaunchKernelGGL(HIP_KERNEL_NAME(dflash_head_norm_rope_bf16_kernel<false>),
                               dim3(kKvHeads, block_size), dim3(64), 0, stream, d_qkv_ + kQDim,
                               L.k_norm, unsigned(kKvHeads), host_ctx_len, kWindow, kRmsEps,
                               kRopeTheta, d_k_, unsigned(kQkvDim), d_ctx_pos, d_rope_freq_);

            launch_dflash_attn_bf16(stream, d_q_, L.k_ring, L.v_ring, d_k_,
                                    d_qkv_ + kQDim + kKvDim, host_ctx_len, block_size, kWindow,
                                    unsigned(kQHeads), unsigned(kKvHeads), unsigned(kQkvDim),
                                    attn_scale, d_attn_pm_, d_attn_pl_, d_attn_po_, d_attn_,
                                    d_ctx_pos, forced_splits);

            launch_w4a16_projection<true, kProjectionRows, FastF16Dequant>(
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

            launch_w4a16_projection<true, kProjectionRows, FastF16Dequant>(
                stream, L.gu_codes, L.gu_meta, d_conv_out_, kHidden, unsigned(block_size), kGateUp,
                kHidden, d_gate_up_, kGateUp);
            hipLaunchKernelGGL(dflash_swiglu_bf16_kernel, dim3((kInter + 255) / 256, block_size),
                               dim3(256), 0, stream, d_gate_up_, unsigned(kInter), d_swiglu_);
            launch_w4a16_projection<true, kProjectionRows, FastF16Dequant>(
                stream, L.dn_codes, L.dn_meta, d_swiglu_, kInter, unsigned(block_size), kHidden,
                kInter, d_delta_, kHidden);
            hipLaunchKernelGGL(dflash_conv2_bf16_kernel, dim3(kHidden / 256, block_size), dim3(256),
                               0, stream, d_delta_, L.mlp_conv_base, d_conv_proj_,
                               unsigned(kHidden), 1u, d_conv_out_);
            hipLaunchKernelGGL(dflash_add_bf16_kernel,
                               dim3((size_t(block_size) * kHidden + 255) / 256), dim3(256), 0,
                               stream, d_h_, d_conv_out_, size_t(block_size) * kHidden);

            if constexpr (!std::is_same_v<std::decay_t<LayerHook>, std::nullptr_t>)
                on_layer(i);
            timing.completed(i);
        }
        timing.finish();

        hipLaunchKernelGGL(dflash_rmsnorm_bf16_kernel, dim3(block_size), dim3(256), 0, stream, d_h_,
                           final_norm_, unsigned(kHidden), kRmsEps, d_h_norm_);
    }

    void enqueue_draft_fwd(hipStream_t stream, int block_size, int splits) {
        enqueue_draft_body<true>(stream, block_size, 0, d_state_ + 1, splits);
    }

    template <bool FastF16Dequant = true>
    void enqueue_draft_head(hipStream_t stream, int block_size) {
        int slots = block_size - 1;
        const uint16_t *pred_h = d_h_norm_ + kHidden;
        launch_w4a16_projection<false, kProjectionRows, FastF16Dequant>(
            stream, lm_head_codes_, lm_head_meta_, pred_h, kHidden, unsigned(slots), kVocab,
            kHidden, d_logits_, kVocab);
    }

    void enqueue_draft_sel(hipStream_t stream, int block_size, int32_t anchor_token = 0,
                           const int32_t *d_anchor = nullptr, bool probabilistic = false,
                           int first = 0, int output_slot = -1) {
        const size_t slot = output_slot < 0 ? active_slot_ : size_t(output_slot);
        int slots = block_size - 1;
        const uint16_t *pred_h = d_h_norm_ + (first + 1) * kHidden;
        launch_bf16_linear<true>(stream, sel_proj_, pred_h, kHidden, unsigned(slots), kSelectorRank,
                                 kHidden, d_h_sel_, kSelectorRank);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(dflash_topk_stage1_kernel<kSelectorTopK>),
                           dim3(kTopkChunks, slots), dim3(256), 0, stream, d_logits_ + size_t(first) * kVocab,
                           unsigned(kVocab), d_topk_vals_, d_topk_ids_);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(dflash_topk_stage2_merge_kernel<kSelectorTopK>),
                           dim3(slots), dim3(256), 0, stream, d_topk_vals_, d_topk_ids_,
                           unsigned(kTopkChunks), d_unary_logits_, d_cand_ids_);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(dflash_selector_walk_kernel<kSelectorTopK>),
                           dim3(1), dim3(256), 0, stream, d_cand_ids_, d_unary_logits_,
                           unsigned(slots), anchor_token, d_h_sel_, sel_pred_, sel_succ_,
                           unsigned(kSelectorRank), d_draft_out_ + slot * (kMaxBlock - 1), d_anchor,
                           probabilistic ? d_samples_ + slot : nullptr);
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
    SpecSamples *d_samples_ = nullptr;
    double *d_rope_freq_ = nullptr;

    int32_t *draft_result() const {
        return d_draft_out_ + active_slot_ * (kMaxBlock - 1);
    }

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
        // Proposals and per-row RNG cursors survive a yield to another slot.
        size_t o_dout = alloc(slots_.size() * size_t(kMaxBlock - 1) * sizeof(int32_t));
        size_t o_samples = alloc(slots_.size() * sizeof(SpecSamples));
        size_t o_state = alloc(2u * sizeof(int32_t));
        size_t o_rope = alloc(64u * sizeof(double));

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
        d_samples_ = reinterpret_cast<SpecSamples *>(ptr(o_samples));
        d_state_ = reinterpret_cast<int32_t *>(ptr(o_state));
        d_rope_freq_ = reinterpret_cast<double *>(ptr(o_rope));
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
