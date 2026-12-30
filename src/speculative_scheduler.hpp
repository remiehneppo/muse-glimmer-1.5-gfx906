#pragma once
#include "plan.hpp"
#include "spec_sampling.hpp"
#include <algorithm>
#include <atomic>
#include <array>
#include <bit>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace muse {

// EMA adaptive draft block policy: switches between {16, 8, 4} and bypasses the drafter
// for kBypassSteps standalone 1-token steps when acceptance stays below 0.18 at block=4.
struct AdaptiveDraftPolicy {
    static constexpr int kBypassSteps = 8;

    float alpha = 0.35f;
    float ema = 0.45f;
    int block_size = 16;
    int bypass_remaining = 0;
    int cycles_at_block = 0;
    int transitions = 0;
    int bypass_bursts = 0;

    explicit AdaptiveDraftPolicy(int initial_block = 16)
        : block_size((initial_block == 4 || initial_block == 8 || initial_block == 16)
                         ? initial_block
                         : 16) {}

    bool in_bypass() const { return bypass_remaining > 0; }
    int current_block() const { return block_size; }

    void consume_bypass_step() {
        if (bypass_remaining <= 0)
            return;
        --bypass_remaining;
        if (bypass_remaining == 0) {
            block_size = 4;
            ema = 0.25f;
            cycles_at_block = 0;
            ++transitions;
        }
    }

    void observe(int accepted_drafts) {
        if (block_size <= 1)
            return;
        float denom = float(block_size - 1);
        float rate = float(accepted_drafts) / denom;
        if (rate < 0.0f)
            rate = 0.0f;
        if (rate > 1.0f)
            rate = 1.0f;
        ema = alpha * rate + (1.0f - alpha) * ema;
        ++cycles_at_block;
        if (cycles_at_block < 2)
            return;

        auto transition_to = [&](int next_block) {
            float scaled = ema * float(block_size - 1) / float(next_block - 1);
            ema = (scaled < 1.0f) ? scaled : 1.0f;
            block_size = next_block;
            cycles_at_block = 0;
            ++transitions;
        };

        if (block_size == 16) {
            if (ema < 0.20f)
                transition_to(8);
        } else if (block_size == 8) {
            if (ema < 0.24f)
                transition_to(4);
            else if (ema >= 0.52f)
                transition_to(16);
        } else if (block_size == 4) {
            if (ema < 0.18f) {
                bypass_remaining = kBypassSteps;
                cycles_at_block = 0;
                ++bypass_bursts;
                ++transitions;
            } else if (ema >= 0.55f) {
                transition_to(8);
            }
        }
    }
};

// End positions form newest-first chains. The hash is only a bucket selector.
// At max_context, four head arrays + four link arrays + IDs use 36 MiB.
class PromptLookup {
    static constexpr std::array<int, 4> lengths{32, 16, 8, 4};
    std::array<std::vector<int>, 4> head, prev;
    std::vector<int> ids;
    unsigned mask;

    unsigned bucket(int end, int n) const {
        unsigned hash = 2166136261u;
        for (int i = end - n; i < end; ++i)
            hash = (hash ^ unsigned(ids[i])) * 16777619u;
        return (hash ^ (hash >> 16)) & mask;
    }

  public:
    explicit PromptLookup(int capacity) {
        if (capacity < 1 || capacity > max_context)
            throw std::invalid_argument("invalid lookup capacity");
        mask = std::bit_ceil(unsigned(capacity)) - 1;
        ids.reserve(capacity);
        for (int i = 0; i < 4; ++i) {
            head[i].resize(mask + 1);
            prev[i].reserve(capacity);
        }
    }

    void append(std::span<const int> committed) {
        if (committed.size() > ids.capacity() - ids.size())
            throw std::length_error("lookup capacity exceeded");
        for (int token : committed) {
            ids.push_back(token);
            int end = int(ids.size());
            for (int i = 0; i < 4; ++i) {
                if (end < lengths[i]) {
                    prev[i].push_back(0);
                    continue;
                }
                int &slot = head[i][bucket(end, lengths[i])];
                prev[i].push_back(slot);
                slot = end;
            }
        }
    }

    std::span<const int> draft() const {
        const int end = int(ids.size());
        for (int i = 0; i < 4; ++i) {
            int n = lengths[i];
            if (end < n + 3)
                continue;
            int steps = 0;
            for (int p = prev[i][end - 1]; p && steps < 128; p = prev[i][p - 1], ++steps) {
                if (end - p >= 3 && std::equal(ids.end() - n, ids.end(), ids.begin() + p - n))
                    return std::span(ids).subspan(p, std::min(15, end - p));
            }
        }
        return {};
    }
};

enum class DraftSource { Target, Lookup, Assistant, Probabilistic };
struct DraftChoice {
    DraftSource source = DraftSource::Target;
    int block = 1;
    bool operator==(const DraftChoice &) const = default;
};

class DraftCosts {
    struct Bucket {
        struct Estimate {
            double ms = 0, tokens = 0;
            unsigned samples = 0;
            double per_token() const { return tokens ? ms / tokens : 0; }
        };
        Estimate history[4][5]{};
        Estimate &estimate(DraftChoice c) {
            return history[int(c.source)][std::countr_zero(unsigned(c.block))];
        }
        DraftChoice active{};
        int slow = 0, bypass = 0;
        double cost(DraftChoice c) { return estimate(c).per_token(); }
    };
    // Attention cost changes at each long-context segment boundary. Do
    // not carry a short-context bypass or draft estimate into the next bin.
    Bucket bins[6]{};
    Bucket &bin(int pos) {
        return bins[(pos >= 32768) + (pos >= 65536) + (pos >= 131072) +
                    (pos >= 262144) + (pos >= 524288)];
    }

  public:
    bool bypassing(int pos) { return bin(pos).bypass > 0; }

    DraftChoice choose(int pos, int available, bool assistant, int max_block,
                       DraftSampling mode = DraftSampling::Off, int remaining = 256) {
        auto &b = bin(pos);
        if (!b.cost({}) || b.bypass)
            return {};
        DraftChoice best{};
        if (mode == DraftSampling::Auto) {
            if (!assistant || max_block < 4)
                return {};
            // A short reply cannot amortize a sweep of six arms. Expand only
            // after sustained prefix acceptance on the smaller block.
            for (int block : {4, 8, 16}) {
                if (block > max_block || (block == 8 && remaining < 24) ||
                    (block == 16 && remaining < 128))
                    break;
                DraftChoice prob{DraftSource::Probabilistic, block};
                DraftChoice match{DraftSource::Assistant, block};
                auto &q = b.estimate(prob);
                if (q.samples < 4)
                    return prob;
                auto winner = prob;
                if (b.cost(prob) > .95 * b.cost({})) {
                    if (block == 4 && b.estimate(match).samples < 3)
                        return match;
                    if (b.cost(match) && b.cost(match) < b.cost(prob))
                        winner = match;
                }
                if (b.cost(winner) > .95 * b.cost(best))
                    break;
                best = winner;
                if (b.estimate(winner).tokens < .70 * block)
                    break;
            }
            // Retry from the cheapest block after a bounded cooldown.
            if (best.source == DraftSource::Target)
                b.bypass = 16;
            return best;
        }
        for (int arm = 0; arm < 6; ++arm) {
            int block = 16 >> (arm % 3);
            auto source = arm < 3 ? DraftSource::Lookup
                          : mode == DraftSampling::Probabilistic ? DraftSource::Probabilistic
                                                                 : DraftSource::Assistant;
            if (block > max_block || (source == DraftSource::Lookup ? available < block - 1 : !assistant))
                continue;
            DraftChoice c{source, block};
            if (!b.cost(c))
                return c;
            if (b.cost(c) < b.cost(best))
                best = c;
        }
        auto current = b.active;
        if (current.block > max_block ||
            ((current.source == DraftSource::Assistant || current.source == DraftSource::Probabilistic) &&
             !assistant) ||
            (current.source == DraftSource::Lookup && available < current.block - 1))
            current = {};
        return b.cost(best) <= .95 * b.cost(current) ? best : current;
    }

    // Return whether this measurement calibrated a previously unseen arm.
    bool observe(int pos, DraftChoice c, double ms, int emitted = 1, bool automatic = false) {
        auto &b = bin(pos);
        auto &e = b.estimate(c);
        const bool calibration = !e.samples;
        // Ratio of smoothed totals gives equal weight to emitted tokens.
        // Averaging ms/token per cycle overweights early rejections.
        const double weight = e.samples < 4 && automatic ? 1. / (e.samples + 1)
                                                        : calibration ? 1. : .25;
        if (e.samples < 4)
            ++e.samples;
        e.ms += weight * (ms - e.ms);
        e.tokens += weight * (emitted - e.tokens);
        b.active = c;
        if (c.source == DraftSource::Target) {
            b.slow = 0;
            if (b.bypass && --b.bypass == 0) {
                auto target = e;
                b = {};
                b.estimate({}) = target;
            }
        } else if (!automatic && ms > b.cost({})) {
            if (++b.slow == 2)
                b.bypass = 16;
        } else {
            b.slow = 0;
        }
        return calibration;
    }
};

class AutoCalibration {
    SamplerConfig sampler_{};
    DraftCosts costs_;

  public:
    // Traced and profiled requests use scheduler-local costs and leave the cache untouched.
    DraftCosts *for_request(const SamplerConfig &sampler, bool tracing, bool profiling) {
        if (tracing || profiling)
            return nullptr;
        if (sampler.top_k != sampler_.top_k || sampler.top_p != sampler_.top_p ||
            sampler.temperature != sampler_.temperature) {
            costs_ = {};
            sampler_ = sampler;
        }
        return &costs_;
    }
};

struct SpeculativeSchedulerConfig {
    int draft_block = 16;
    int chunk_size = 128;
    int capacity = max_context;
    bool has_assistant = false;
    bool adaptive_block = false;
    bool lookup = false;
    bool cost_policy = false;
    DraftSampling sampling = DraftSampling::Off;
    DraftCosts *calibration = nullptr;
    const std::atomic<int> *decoders = nullptr;
};

enum class SpeculativeStepKind { Standalone, Verify };

struct SpeculativeStepPlan {
    SpeculativeStepKind kind = SpeculativeStepKind::Standalone;
    DraftChoice choice{};
    int standalone_cap = 1;
    bool adaptive_bypass = false;
    bool cost_bypass = false;
    bool is_forced = false;
    std::span<const int> lookup_draft{};
};

// Coordinates draft source arbitration (target standalone, prompt lookup, DFlash-2 assistant),
// adaptive/cost bypass state, block-size guards, and lookup indexing.
class SpeculativeScheduler {
    using Clock = std::chrono::steady_clock;

    SpeculativeSchedulerConfig cfg_;
    AdaptiveDraftPolicy policy_;
    DraftCosts local_costs_;
    DraftCosts &costs_;
    std::optional<PromptLookup> index_;
    size_t indexed_ = 0;
    int calibration_cycles_ = 0;
    double calibration_ms_ = 0.0;
    std::array<int, 3> block_cycles_{};
    int total_bypass_steps_ = 0;
    int lookup_hits_ = 0;
    int lookup_accepted_ = 0;
    double lookup_ms_ = 0.0;

    void observe_cost(int pos, DraftChoice choice, double ms, int emitted) {
        const bool automatic = cfg_.sampling == DraftSampling::Auto;
        if (costs_.observe(pos, choice, automatic ? ms : ms / emitted,
                           automatic ? emitted : 1, automatic)) {
            ++calibration_cycles_;
            calibration_ms_ += ms;
        }
    }

  public:
    explicit SpeculativeScheduler(const SpeculativeSchedulerConfig &cfg)
        : cfg_(cfg), policy_(cfg.draft_block),
          costs_(cfg.calibration ? *cfg.calibration : local_costs_) {}

    SpeculativeScheduler(const SpeculativeScheduler &) = delete;
    SpeculativeScheduler &operator=(const SpeculativeScheduler &) = delete;

    SpeculativeStepPlan decide(int verify_pos, int rem_out, bool is_forced,
                               std::span<const int> prompt, int limit,
                               std::span<const int> out) {
        const int cap_rem = cfg_.capacity - verify_pos;
        const bool bypass = cfg_.adaptive_block && !cfg_.cost_policy && policy_.in_bypass();
        const bool cost_bypass = cfg_.cost_policy && costs_.bypassing(verify_pos);

        std::span<const int> copy;
        if (cfg_.lookup && !bypass && !cost_bypass && rem_out > 2 && !is_forced) {
            auto t0 = Clock::now();
            if (!index_) {
                index_.emplace(int(prompt.size()) + limit);
                index_->append(prompt);
            }
            index_->append(out.subspan(indexed_));
            indexed_ = out.size();
            copy = index_->draft();
            lookup_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }

        int max_block =
            !cfg_.adaptive_block || cfg_.cost_policy ? cfg_.draft_block : policy_.current_block();
        // Keep the packed verify projection within the 16-row small-M
        // kernels. Fixed blocks and forced replay retain their exact schedule.
        if (cfg_.adaptive_block && !is_forced && cfg_.decoders) {
            const int active = cfg_.decoders->load();
            max_block = std::min(max_block, active >= 3 ? 4 : active == 2 ? 8 : 16);
        }
        if (!is_forced && !cfg_.lookup && !cfg_.cost_policy) {
            // Preserve the original DFlash tail and capacity guards.
            if (rem_out <= 3)
                max_block = std::min(max_block, 4);
            else if (rem_out <= 7)
                max_block = std::min(max_block, 8);
            if (cap_rem < max_block)
                max_block = cfg_.adaptive_block && cap_rem >= 8 ? 8
                            : cfg_.adaptive_block && cap_rem >= 4 ? 4
                                                                  : 1;
        } else if (!is_forced) {
            while (max_block > 1 && (max_block > cap_rem || max_block > rem_out + 1))
                max_block /= 2;
        }

        DraftChoice choice{};
        if (!bypass && (is_forced || rem_out > 2)) {
            if (cfg_.cost_policy)
                choice = costs_.choose(verify_pos, int(copy.size()), cfg_.has_assistant,
                                       max_block, cfg_.sampling, rem_out);
            else if (!copy.empty()) {
                int block = max_block;
                while (block > int(copy.size()) + 1)
                    block /= 2;
                choice = {DraftSource::Lookup, block};
            } else if (cfg_.has_assistant) {
                choice = {cfg_.sampling == DraftSampling::Probabilistic
                              ? DraftSource::Probabilistic : DraftSource::Assistant, max_block};
            }
        }

        SpeculativeStepPlan plan{};
        plan.choice = choice;
        plan.adaptive_bypass = bypass;
        plan.cost_bypass = cost_bypass || (cfg_.cost_policy && costs_.bypassing(verify_pos));
        if (plan.cost_bypass)
            ++total_bypass_steps_;
        plan.is_forced = is_forced;
        if (choice.block < 4) {
            plan.kind = SpeculativeStepKind::Standalone;
            plan.standalone_cap =
                bypass ? std::min(policy_.bypass_remaining, cfg_.chunk_size)
                       : (cfg_.has_assistant && rem_out <= 2 && !cfg_.cost_policy ? rem_out : 1);
            return plan;
        }

        plan.kind = SpeculativeStepKind::Verify;
        ++block_cycles_[choice.block == 4 ? 0 : choice.block == 8 ? 1 : 2];
        if (choice.source == DraftSource::Lookup)
            plan.lookup_draft = copy.first(size_t(choice.block - 1));
        return plan;
    }

    void on_bypass_step() {
        ++total_bypass_steps_;
        policy_.consume_bypass_step();
    }

    void observe_standalone(int verify_pos, double elapsed_ms) {
        if (cfg_.cost_policy)
            observe_cost(verify_pos, {}, elapsed_ms, 1);
    }

    void observe_verify(int verify_pos, const SpeculativeStepPlan &step, int n_match, int emitted,
                        double elapsed_ms) {
        if (step.choice.source == DraftSource::Lookup) {
            ++lookup_hits_;
            lookup_accepted_ += std::min(n_match, emitted);
        }
        if (cfg_.adaptive_block && !cfg_.cost_policy &&
            step.choice.source != DraftSource::Lookup) {
            if (cfg_.decoders && step.choice.block < policy_.block_size)
                policy_.block_size = step.choice.block;
            policy_.observe(std::max(0, emitted - 1));
        }
        if (cfg_.cost_policy)
            observe_cost(verify_pos, step.choice, elapsed_ms, std::max(1, emitted));
    }

    int capacity() const { return cfg_.capacity; }
    bool cost_policy() const { return cfg_.cost_policy; }
    const AdaptiveDraftPolicy &policy() const { return policy_; }
    int calibration_cycles() const { return calibration_cycles_; }
    double calibration_ms() const { return calibration_ms_; }
    const std::array<int, 3> &block_cycles() const { return block_cycles_; }
    int total_bypass_steps() const { return total_bypass_steps_; }
    int lookup_hits() const { return lookup_hits_; }
    int lookup_accepted() const { return lookup_accepted_; }
    double lookup_ms() const { return lookup_ms_; }
};

struct VerifyResult {
    bool swa_backup;
    int matches = -1; // A negative count requests host comparison (greedy/lookup).
};

template <typename D>
concept SpeculativeDriverPort = requires(
    D &d, int pos, int tok, int idx, int count, int block, bool b, bool &bref,
    const SpeculativeStepPlan &plan, std::span<const int> drafts,
    std::vector<int> &vids, std::vector<int32_t> &preds) {
    { d.position() } -> std::same_as<int>;
    { d.ensure_capacity_for_token(pos, tok) } -> std::same_as<void>;
    { d.flush_deferred_events() } -> std::same_as<void>;
    { d.step_standalone(pos, tok, idx, bref) } -> std::same_as<int>;
    { d.finish_standalone_batch(count, b) } -> std::same_as<void>;
    { d.verify_block(pos, tok, plan, drafts, vids, preds) } -> std::same_as<VerifyResult>;
    { d.rollback_and_commit(pos, count, block, b, b) } -> std::same_as<void>;
};

struct SpeculativeLoopSummary {
    int cycles = 0;
    int total_proposed = 0;
    int total_accepted = 0;
    int matched_emitted = 0, rejected = 0, verified_emitted = 0, probabilistic_cycles = 0;
    std::vector<double> cycle_times_ms;
    std::vector<double> step_times_ms;
};

template <SpeculativeDriverPort Driver>
SpeculativeLoopSummary run_speculative_loop(
    Driver &driver, SpeculativeScheduler &scheduler, std::span<const int> prompt, int anchor,
    int limit, int eos_id, int eot_id, const std::vector<std::vector<int>> *forced_cycles,
    std::vector<int> &out, const std::function<bool(int)> &emit) {
    using Clock = std::chrono::steady_clock;
    auto elapsed_ms = [](Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };

    SpeculativeLoopSummary summary{};
    std::vector<int> verify_ids;
    std::vector<int32_t> preds;
    bool device_ready = false;

    while (anchor != eos_id && anchor != eot_id && int(out.size()) < limit) {
        const int verify_pos = driver.position();
        if (scheduler.capacity() - verify_pos <= 0)
            driver.ensure_capacity_for_token(verify_pos, anchor);
        const int rem_out = limit - int(out.size());
        const bool is_forced = forced_cycles && size_t(summary.cycles) < forced_cycles->size();
        const auto c0 = Clock::now();
        const SpeculativeStepPlan step =
            scheduler.decide(verify_pos, rem_out, is_forced, prompt, limit, out);

        if (step.kind == SpeculativeStepKind::Standalone) {
            driver.flush_deferred_events();
            int done = 0;
            while (done < step.standalone_cap && anchor != eos_id && anchor != eot_id &&
                   int(out.size()) < limit && driver.position() < scheduler.capacity()) {
                const auto s0 = Clock::now();
                anchor = driver.step_standalone(verify_pos, anchor, done, device_ready);
                summary.step_times_ms.push_back(elapsed_ms(s0));
                out.push_back(anchor);
                ++done;
                if (step.adaptive_bypass)
                    scheduler.on_bypass_step();
                if (emit && !emit(anchor))
                    limit = int(out.size());
            }
            driver.finish_standalone_batch(done, scheduler.cost_policy());
            if (done > 0)
                scheduler.observe_standalone(verify_pos, elapsed_ms(c0) / double(done));
            continue;
        }

        device_ready = false;
        const int cur_block = step.choice.block;
        std::span<const int> drafts{};
        if (step.is_forced) {
            drafts = (*forced_cycles)[size_t(summary.cycles)];
            if (int(drafts.size()) != cur_block - 1)
                throw std::invalid_argument("forced_cycles entry size mismatch");
        } else if (step.choice.source == DraftSource::Lookup) {
            drafts = step.lookup_draft;
        }

        verify_ids.resize(size_t(cur_block));
        preds.resize(size_t(cur_block));
        const auto verification =
            driver.verify_block(verify_pos, anchor, step, drafts, verify_ids, preds);

        int n_match = std::max(0, verification.matches);
        while (verification.matches < 0 && n_match < cur_block - 1 &&
               preds[size_t(n_match)] == verify_ids[size_t(n_match + 1)]) {
            ++n_match;
        }

        int emitted = 0;
        bool cancelled_emit = false;
        for (int j = 0; j <= n_match; ++j) {
            if (int(out.size()) >= limit)
                break;
            const int tok = preds[size_t(j)];
            out.push_back(tok);
            ++emitted;
            anchor = tok;
            if (emit && !emit(tok)) {
                limit = int(out.size());
                cancelled_emit = true;
            }
            if (tok == eos_id || tok == eot_id || cancelled_emit)
                break;
        }

        const int kv_commit = emitted;
        const int accepted = std::min(n_match, emitted);
        summary.total_proposed += (cur_block - 1);
        summary.total_accepted += accepted;
        summary.matched_emitted += std::min(n_match, emitted);
        summary.verified_emitted += emitted;
        summary.rejected += n_match < cur_block - 1 && emitted > n_match;
        summary.probabilistic_cycles += step.choice.source == DraftSource::Probabilistic;

        driver.rollback_and_commit(verify_pos, kv_commit, cur_block, verification.swa_backup,
                                   scheduler.cost_policy());
        const double cycle_ms = elapsed_ms(c0);
        scheduler.observe_verify(verify_pos, step, n_match, emitted, cycle_ms);

        summary.cycle_times_ms.push_back(cycle_ms);
        if (emitted > 0) {
            const double per_tok = cycle_ms / double(emitted);
            for (int k = 0; k < emitted; ++k)
                summary.step_times_ms.push_back(per_tok);
        }
        ++summary.cycles;
    }

    driver.flush_deferred_events();
    return summary;
}

} // namespace muse
