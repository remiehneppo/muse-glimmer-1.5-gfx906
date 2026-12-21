#include "engine.hpp"
#include "trace.hpp"
#include <charconv>
#include <chrono>
#include <iostream>
#include <string>

using namespace muse;

static int number(std::string_view s) {
    int v;
    auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc{} || end != s.data() + s.size())
        throw std::invalid_argument("expected integer");
    return v;
}

static void benchmark(Engine &model, std::span<const int> ids) {
    using Clock = std::chrono::steady_clock;
    using ms = std::chrono::duration<double, std::milli>;
    auto prompt = ids.first(ids.size() - 128);
    for (int rep = -2; rep < 5; ++rep) {
        model.reset();
        Timing prefill{};
        auto start = Clock::now();
        int first = model.forward(prompt, {}, &prefill);
        auto split = Clock::now();
        double device = 0;
        for (int id : ids.last(128)) {
            Timing step{};
            model.forward({&id, 1}, {}, &step);
            device += step.total_ms;
        }
        auto end = Clock::now();
        if (rep >= 0)
            std::cout << "{\"sample\":" << rep << ",\"depth\":" << prompt.size()
                      << ",\"chunk\":" << model.plan().chunk << ",\"first_id\":" << first
                      << ",\"pp_device_ms\":" << prefill.to_logits_ms
                      << ",\"ttft_ids_ms\":" << ms(split - start).count()
                      << ",\"tg128_device_ms\":" << device
                      << ",\"tg128_wall_ms\":" << ms(end - split).count() << "}\n";
    }
}

int main(int argc, char **argv) try {
    if (argc < 3 || argc > 6)
        throw std::invalid_argument(
            "usage: muse MODEL TOKENS|bench|logits|trace [CAPACITY [CHUNK [P1|QG|Q]]] < prompt.ids");
    std::string_view action = argv[2];
    bool bench = action == "bench", trace = action == "trace", dump = trace || action == "logits";
    int limit = bench || dump ? 0 : number(action);
    int capacity = argc >= 4 ? number(argv[3]) : 8192;
    int chunk = argc >= 5 ? number(argv[4]) : std::min(512, capacity);
    std::string_view mode = argc == 6 ? argv[5] : "P1";
    Plan plan(capacity, chunk, parse_cache(mode));
    std::vector<int> prompt;
    for (std::string s; std::cin >> s;) {
        if (int(prompt.size()) >= capacity)
            throw std::invalid_argument("prompt too long");
        prompt.push_back(number(s));
    }
    if (!std::cin.eof() || (bench && prompt.size() <= 128) || (!bench && !dump && limit <= 0))
        throw std::invalid_argument("invalid input or generation limit");
    plan.validate(0, prompt, limit);
    Engine model(argv[1], plan);
    if (bench) {
        benchmark(model, prompt);
        return 0;
    }
    if (dump) {
        std::vector<float> logits(vocab);
        if (trace && model.plan().chunk != chunk)
            throw std::runtime_error("trace requires the requested chunk size");
        int id = model.forward(prompt, logits, nullptr, trace ? &std::cout : nullptr);
        if (trace) {
            int pos = int(prompt.size()) - 1;
            write_record(std::cout, "logits", pos, 1, std::as_bytes(std::span(logits)));
            write_record(std::cout, "greedy", pos, 1, std::as_bytes(std::span(&id, 1)));
            return std::cout.flush() ? 0 : 1;
        }
        std::cerr << "greedy=" << id << '\n';
        std::cout.write(reinterpret_cast<const char *>(logits.data()), vocab * sizeof(float));
        return std::cout ? 0 : 1;
    }
    auto start = std::chrono::steady_clock::now();
    auto output = generate(plan, prompt, limit, [&](auto ids) { return model.forward(ids); });
    std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
    for (auto token : output)
        std::cout << token << '\n';
    auto last = output.back();
    std::cerr << "prompt=" << prompt.size() << " generated=" << output.size() << " stop="
              << (last == eos   ? "EOS"
                  : last == eot ? "EOT"
                                : "limit")
              << " elapsed_ms=" << elapsed.count() << '\n';
} catch (const std::exception &e) {
    std::cerr << "muse: " << e.what() << '\n';
    return 1;
}
