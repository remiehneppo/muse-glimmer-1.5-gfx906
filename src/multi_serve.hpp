#pragma once
#include <utility>
#include "session_coordinator.hpp"
#include <array>
#include <atomic>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <thread>

namespace muse {

// Slot threads keep the synchronous generation stacks. Only the ticket owner
// may touch the engine, transfer channel or shared cache. The reader never
// takes a GPU ticket, even while delivering an ACK or cancellation.
class TurnQueue {
    std::mutex mu_;
    std::condition_variable ready_;
    uint64_t issued_ = 0, serving_ = 0;
public:
    void enter() {
        std::unique_lock lock(mu_);
        auto ticket = issued_++;
        ready_.wait(lock, [&] { return ticket == serving_; });
    }
    void leave() {
        std::lock_guard lock(mu_);
        ++serving_;
        ready_.notify_all();
    }
};

struct ServeTurn {
    inline static thread_local ServeTurn *current = nullptr;
    std::function<void()> rotate;
    int batch_size = 1;
    int target_graph_replays = 0;
    int packed_draft_heads = 0;
    // One contribution per participating request per target pass, even if
    // the pass emits multiple accepted tokens (or none).
    std::array<uint64_t, 3> target_passes{};
    void record_target_pass(int width) {
        ++target_passes.at(size_t(width - 1));
        batch_size = width;
    }
    bool speculative = false;
    int prefill_rows = 128;
    std::atomic<int> *active = nullptr;
    std::atomic<int> *decoders = nullptr;
    bool decoding = false;
    void start_decode() {
        if (!decoding && decoders) {
            decoding = true;
            ++*decoders;
        }
    }
    int chunk(int maximum) const {
        // Full tiles during concurrent cold prefill. Short tiles protect
        // inter-token latency only when another stream is already decoding.
        bool contested = decoders ? decoders->load() > 0 : active->load() > 1;
        return contested ? std::min(maximum, prefill_rows) : maximum;
    }
    void prefill(double ms) {
        if (ms > 0) {
            ema = ema == 0 ? ms : .75 * ema + .25 * ms;
            prefill_rows = ema > 50 ? 64 : 128;
        }
        rotate();
    }
private:
    double ema = 0;
};

// All coordinator messages are complete JSON objects flushed with std::endl.
class RoutedOutput : public std::stringbuf {
    std::function<void(std::string)> send_;
public:
    explicit RoutedOutput(std::function<void(std::string)> send) : send_(std::move(send)) {}
    int sync() override {
        auto line = str();
        str("");
        if (!line.empty()) send_(std::move(line));
        return 0;
    }
};

template<class Coordinator, class Bind>
void multi_serve(std::vector<std::unique_ptr<Coordinator>> &coordinators, Bind bind,
                 size_t effective_l1, size_t kv_per_slot, std::istream &in, std::ostream &out) {
    struct Slot {
        std::string handle, workspace, session, ack, line;
        bool waiting = false, exclusive = false, clear = false;
        std::atomic<bool> cancelled{false};
        std::condition_variable changed;
        std::thread worker;
    };
    std::vector<Slot> slots(coordinators.size());
    TurnQueue gpu;
    std::mutex state;
    std::atomic<int> active{0}, decoders{0};
    bool closing = false;
    auto worker = [&](size_t index) {
        auto &s = slots[index];
        std::unique_lock lock(state);
        while (true) {
            s.changed.wait(lock, [&] { return closing || !s.handle.empty(); });
            if (s.handle.empty()) return;
            const std::string handle = s.handle;
            lock.unlock();
            gpu.enter();
            ServeTurn turn;
            turn.active = &active;
            turn.decoders = &decoders;
            turn.rotate = [&] {
                gpu.leave();
                gpu.enter();
                bind(index);
            };
            ServeTurn::current = &turn;
            std::string terminal;
            auto emit = [&](std::string line) {
                bool token = line.find("\"token\":") != std::string::npos;
                if (!token) { terminal = std::move(line); return; }
                std::lock_guard guard(state);
                s.waiting = line.find("\"ack\":true") != std::string::npos;
                out << "{\"handle\":\"" << handle << "\",\"batch_size\":" << turn.batch_size
                    << ",\"dflash_active\":" << (turn.speculative ? "true" : "false")
                    << ',' << line.substr(1) << std::flush;
            };
            RoutedOutput buffer(emit);
            std::ostream routed(&buffer);
            auto ack = [&](std::string &answer) {
                lock.lock();
                auto received = [&] { return s.cancelled || !s.ack.empty(); };
                // Keep a short burst of accepted draft tokens together. Let
                // other slots advance if the consumer stalls beyond one ms.
                bool yielded = !s.changed.wait_for(lock, std::chrono::milliseconds(1), received);
                if (yielded) {
                    gpu.leave();
                    s.changed.wait(lock, received);
                }
                answer = std::exchange(s.ack, {});
                s.waiting = false;
                lock.unlock();
                if (yielded) {
                    gpu.enter();
                    bind(index);
                }
                return !s.cancelled.load();
            };
            try {
                // A workspace/all clear must invalidate idle prefixes as well
                // as the shared checkpoint cache. No other slot runs here.
                if (s.clear) {
                    for (size_t i = 0; i < slots.size(); ++i) {
                        if (i == index) continue;
                        bind(i);
                        std::ostringstream discard;
                        coordinators[i]->handle_line(s.line, discard, std::cerr,
                            [] { return false; }, nullptr, ack);
                    }
                }
                bind(index);
                coordinators[index]->handle_line(s.line, routed, std::cerr,
                    [&] { return s.cancelled.load(); }, nullptr, ack);
            } catch (const std::exception &e) {
                std::cerr << "slot failure: " << e.what() << '\n';
            }
            if (turn.decoding) --decoders;
            ServeTurn::current = nullptr;
            gpu.leave();
            lock.lock();
            --active;
            s.handle.clear();
            s.line.clear();
            s.waiting = false;
            if (terminal.empty()) terminal = "{\"error\":\"slot failure\"}\n";
            out << "{\"handle\":\"" << handle << "\",\"active_kv_bytes\":" << active.load() * kv_per_slot
                << ",\"target_graph_replays\":" << turn.target_graph_replays
                << ",\"packed_draft_heads\":" << turn.packed_draft_heads
                << ",\"target_passes_b1\":" << turn.target_passes[0]
                << ",\"target_passes_b2\":" << turn.target_passes[1]
                << ",\"target_passes_b3\":" << turn.target_passes[2]
                << "," << terminal.substr(1) << std::flush;
        }
    };
    for (size_t i = 0; i < slots.size(); ++i)
        slots[i].worker = std::thread(worker, i);
    std::string line;
    while (std::getline(in, line)) {
        std::string handle;
        try {
            if (line.size() > (128ULL << 20)) throw std::invalid_argument("line too long");
            auto f = parse_flat_json(line);
            handle = validate_serve_id(f.at("handle"));
            auto op = validate_serve_id(f.at("op"));
            auto field = [&](const char *k) {
                return f.contains(k) ? validate_serve_id(f.at(k)) : std::string("default");
            };
            std::lock_guard guard(state);
            auto it = std::find_if(slots.begin(), slots.end(), [&](auto &s) { return s.handle == handle; });
            if (op == "cancel" || op == "ack") {
                if (it == slots.end()) continue;
                if (op == "cancel") it->cancelled = true;
                else if (it->waiting && it->ack.empty()) {
                    auto value = field("ack");
                    if (value != "next" && value != "stop") it->cancelled = true;
                    else it->ack = value;
                }
                it->changed.notify_one();
                continue;
            }
            if (it != slots.end()) continue; // never terminate a live handle on duplicate input
            if (op != "submit") throw std::invalid_argument("expected submit");
            auto ws = field("workspace_id"), session = field("session_id");
            bool exclusive = f.contains("rgb") || f.contains("rgb_frames") || f.contains("clear_cache");
            Slot *target = nullptr;
            for (auto &s : slots) {
                bool same = s.workspace == ws && s.session == session;
                if (!s.handle.empty()) {
                    if (same || exclusive || s.exclusive) throw std::invalid_argument("slot conflict");
                } else if (!target || same) target = &s;
            }
            if (!target) throw std::invalid_argument("no slot");
            target->clear = f.contains("clear_cache");
            if (!target->clear) {
                target->workspace = ws;
                target->session = session;
            }
            target->exclusive = exclusive;
            target->ack.clear();
            target->cancelled = false;
            target->handle = handle;
            target->line = std::move(line);
            ++active;
            out << "{\"handle\":\"" << handle << "\",\"accepted\":true,\"slot\":"
                << (target - slots.data()) << ",\"effective_l1_bytes\":" << effective_l1
                << ",\"active_kv_bytes\":" << active.load() * kv_per_slot << "}" << std::endl;
            target->changed.notify_one();
        } catch (const std::exception &e) {
            std::lock_guard guard(state);
            out << "{\"handle\":\"" << handle << "\",\"error\":\"invalid multi-slot command\"}" << std::endl;
        }
    }
    {
        std::lock_guard guard(state);
        closing = true;
        for (auto &s : slots) { s.cancelled = true; s.changed.notify_one(); }
    }
    for (auto &s : slots) s.worker.join();
}
} // namespace muse
