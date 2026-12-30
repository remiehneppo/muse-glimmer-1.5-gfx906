// Interactive protocol tests without HIP, redirected pipes or model weights.
#include "multi_serve.hpp"
#include <cassert>
#include <deque>
#include <random>
#include <set>

namespace {
using namespace muse;
using namespace std::chrono_literals;
using Event = std::map<std::string, std::string>;

struct Lines : std::streambuf {
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<std::string> pending;
    std::string current;

    void push(std::string s) {
        std::lock_guard lock(mutex);
        pending.push_back(std::move(s));
        ready.notify_one();
    }

    std::string pop() {
        std::unique_lock lock(mutex);
        if (!ready.wait_for(lock, 5s, [&] { return !pending.empty(); }))
            throw std::runtime_error("timed out waiting for protocol event");
        auto line = std::move(pending.front());
        pending.pop_front();
        return line;
    }

    int_type underflow() override {
        current = pop();
        if (current.empty()) return traits_type::eof();
        setg(current.data(), current.data(), current.data() + current.size());
        return traits_type::to_int_type(*gptr());
    }
};

struct FakeCoordinator {
    size_t index;
    std::atomic<size_t> &bound;

    template<class Cancel, class Ack>
    void handle_line(const std::string &line, std::ostream &out, std::ostream &,
                     Cancel cancelled, std::nullptr_t, Ack ack) {
        auto *turn = ServeTurn::current;
        assert(turn && bound.load() == index);
        assert(parse_flat_json(line).contains("session_id"));
        turn->prefill(60);
        assert(bound.load() == index && turn == ServeTurn::current);
        turn->speculative = true;
        turn->record_target_pass(int(index) + 1);
        int emitted = 0;
        while (!cancelled()) {
            out << "{\"token\":" << ++emitted << ",\"ack\":true}" << std::endl;
            std::string command;
            auto ok = ack(command);
            assert(bound.load() == index && turn == ServeTurn::current);
            if (!ok || command == "stop") break;
            assert(command == "next");
        }
        out << "{\"cancelled\":" << (cancelled() ? "true" : "false")
            << ",\"emitted\":" << emitted << "}" << std::endl;
    }
};
} // namespace

int main() {
    std::atomic<int> active{3};
    ServeTurn turn;
    turn.active = &active;
    int rotations = 0;
    turn.rotate = [&] { ++rotations; };
    turn.prefill(70);
    assert(turn.chunk(512) == 64);
    for (int i = 0; i < 4; ++i) turn.prefill(10);
    assert(turn.chunk(512) == 128 && turn.chunk(32) == 32 && rotations == 5);
    active = 1;
    assert(turn.chunk(512) == 512);

    std::atomic<int> decoders{0};
    turn.decoders = &decoders;
    active = 3;
    assert(turn.chunk(512) == 512);
    turn.start_decode();
    turn.start_decode();
    assert(decoders == 1 && turn.chunk(512) == 128);

    Lines commands, replies;
    std::istream in(&commands);
    RoutedOutput output([&](auto s) { replies.push(std::move(s)); });
    std::ostream out(&output);
    std::atomic<size_t> bound{99};
    std::vector<std::unique_ptr<FakeCoordinator>> workers;
    for (size_t i = 0; i < 3; ++i)
        workers.push_back(std::make_unique<FakeCoordinator>(i, bound));
    std::thread server([&] {
        multi_serve(workers, [&](size_t i) { bound = i; }, 1024, 128, in, out);
    });

    auto send = [&](const std::string &id, const std::string &op, std::string fields = "") {
        commands.push("{\"handle\":\"" + id + "\",\"op\":\"" + op + "\"" + fields + "}\n");
    };
    auto receive = [&](const std::string &id) {
        Event ev = parse_flat_json(replies.pop());
        assert(validate_serve_id(ev.at("handle")) == id);
        return ev;
    };
    auto ack = [&](const std::string &id, const std::string &value) {
        send(id, "ack", ",\"ack\":\"" + value + "\"");
    };
    std::array<std::string, 3> handles;
    std::array<int, 3> emitted{};
    int generation = 0;
    auto token = [&](int i) {
        auto ev = receive(handles[i]);
        assert(ev.at("ack") == "true" && ev.at("dflash_active") == "true");
        assert(std::stoi(ev.at("batch_size")) == i + 1);
        assert(std::stoi(ev.at("token")) == ++emitted[i]);
    };
    auto submit = [&](int i, int running) {
        auto &id = handles[i];
        id = "turn" + std::to_string(++generation);
        emitted[i] = 0;
        // Same session name in two distinct workspaces is legal.
        send(id, "submit", ",\"workspace_id\":\"w" + std::to_string(i) + "\",\"session_id\":\"shared\"");
        auto ev = receive(id);
        assert(ev.at("accepted") == "true" && std::stoi(ev.at("slot")) == i);
        assert(ev.at("effective_l1_bytes") == "1024");
        assert(std::stoi(ev.at("active_kv_bytes")) == running * 128);
        token(i);
    };
    submit(0, 1);
    send("busy", "submit", ",\"workspace_id\":\"w0\",\"session_id\":\"shared\"");
    assert(receive("busy").contains("error"));
    send("exclusive", "submit", ",\"session_id\":\"other\",\"clear_cache\":true");
    assert(receive("exclusive").contains("error"));
    submit(1, 2);
    submit(2, 3);
    send("full", "submit", ",\"session_id\":\"fourth\"");
    assert(receive("full").contains("error"));
    // Slot 0 remains stalled on its first token until the other slots have made progress.
    for (int round = 0; round < 16; ++round) {
        for (int i : {1, 2}) {
            ack(handles[i], "next");
            token(i);
        }
    }
    std::mt19937 rng(906);
    for (int event = 0; event < 10000; ++event) {
        int slot = rng() % 3;
        auto id = handles[slot];
        auto action = rng() % 10;
        if (action < 7) {
            ack(id, "next");
            token(slot);
            continue;
        }
        if (action == 7) send(id, "cancel");
        else ack(id, action == 8 ? "stop" : "invalid");
        auto done = receive(id);
        assert(done.at("cancelled") == (action == 8 ? "false" : "true"));
        assert(std::stoi(done.at("emitted")) == emitted[slot]);
        for (int i = 0; i < 3; ++i)
            assert(done.at("target_passes_b" + std::to_string(i + 1)) == (slot == i ? "1" : "0"));
        submit(slot, 3);
        // A recycled slot cannot be controlled by an earlier handle.
        ack(id, "stop");
        send(id, "cancel");
    }
    commands.push({}); // EOF while three slots await ACK.
    server.join();
    std::set<std::string> closing(handles.begin(), handles.end());
    while (!closing.empty()) {
        auto ev = parse_flat_json(replies.pop());
        assert(ev.at("cancelled") == "true");
        assert(closing.erase(validate_serve_id(ev.at("handle"))) == 1);
    }
    assert(replies.pending.empty());
}
