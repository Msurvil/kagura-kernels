// SPDX-License-Identifier: MIT
#include <dspark/dspark.hpp>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace dspark;

struct Options {
    ModelConfig model;
    PoolConfig pool;
    Backend backend = Backend::automatic;
    std::size_t rounds = 20;
};

std::size_t number(std::string_view value) {
    if (value.empty()) throw std::invalid_argument("Missing numeric argument");
    std::size_t n{};
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, n);
    if (parsed.ec != std::errc{} || parsed.ptr != end) throw std::invalid_argument("Invalid number");
    return n;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        const auto split = arg.find('=');
        const auto key = arg.substr(0, split);
        const auto value = split == arg.npos ? std::string_view{} : arg.substr(split + 1);
        if (arg == "--mixed") {
            o.model.gate = Format::iq1_s;
            o.model.up = Format::bf16;
        } else if (key == "--threads") o.pool.threads = number(value);
        else if (key == "--reserve") o.pool.reserve_tail_cores = number(value);
        else if (key == "--layers") o.model.layers = number(value);
        else if (key == "--vocab") o.model.vocab = number(value);
        else if (key == "--rounds") o.rounds = number(value);
        else if (arg == "--backend=scalar") o.backend = Backend::scalar;
        else if (arg == "--backend=avx2") o.backend = Backend::avx2;
        else if (arg == "--backend=vnni") o.backend = Backend::vnni;
        else if (arg == "--backend=auto") o.backend = Backend::automatic;
        else throw std::invalid_argument("Use --threads=N --reserve=N --layers=N --vocab=N "
                                         "--rounds=N --backend=auto|scalar|avx2|vnni --mixed");
    }
    if (!o.rounds) throw std::invalid_argument("Use at least one round");
    return o;
}

struct Measurement {
    RolloutStats stats;
    std::vector<double> samples;
    double median = 0;
    double mean() const { return stats.elapsed_ms / double(samples.size()); }
    void finish() {
        std::sort(samples.begin(), samples.end());
        median = (samples[samples.size()/2] + samples[(samples.size()-1)/2]) / 2;
    }
};

void run(const Options& o) {
    DraftWorkspace work(o.pool, o.backend);
    DraftModel model(o.model);
    std::cout << std::fixed << std::setprecision(3) << name(work.backend())
              << " threads=" << work.cpus().size() << " reserved=" << o.pool.reserve_tail_cores
              << " layers=" << o.model.layers << " vocab=" << o.model.vocab
              << (o.model.gate == Format::iq1_s ? " mixed" : " Q8_0")
              << " rounds=" << o.rounds << '\n';

    std::array<State, 8> inputs;
    for (std::size_t i = 0; i < inputs.size(); ++i)
        for (std::size_t j = 0; j < hidden; ++j)
            inputs[i][j] = std::sin(float(j) * (0.013f + float(i) * 0.031f));

    std::uint64_t checksum = 0;
    for (const auto& input : inputs) model.step(work, input, 8);
    Measurement single;
    single.samples.reserve(o.rounds);
    for (std::size_t i = 0; i < o.rounds; ++i) {
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        auto result = model.step(work, inputs[i % inputs.size()], 8);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        single.samples.push_back(ms);
        single.stats.elapsed_ms += ms;
        checksum += std::uint64_t(result.top[0].token_id);
    }
    single.finish();
    std::cout << "Top-8 step  median=" << single.median << " ms/step  mean=" << single.mean()
              << " ms/step  target <1.500 ms/step\n";

    auto measure = [&](ChainOptions opt) {
        Measurement m;
        m.samples.reserve(o.rounds);
        for (std::size_t i = 0; i < o.rounds; ++i) {
            auto chain = model.rollout_chain(work, inputs[i % inputs.size()], opt);
            m.samples.push_back(chain.elapsed_ms);
            m.stats.add(chain);
            for (std::size_t j = 0; j < chain.length; ++j)
                checksum += std::uint64_t(chain.tokens[j].token_id);
        }
        m.finish();
        return m;
    };
    const auto four = measure({4});
    const auto six = measure({6});
    std::cout << "4-step  median=" << four.median << " ms  mean=" << four.mean() << " ms\n"
              << "6-step  median=" << six.median << " ms  mean=" << six.mean() << " ms\n";

    // Alternate the order of full and thresholded trials on each input.
    for (const ChainOptions opt : {ChainOptions{6, 0.2f, 0.05f}, ChainOptions{6, 0.2f, 0.35f},
                                   ChainOptions{6, 0.99f, 1.0f}}) {
        RolloutStats baseline, stopped;
        for (std::size_t i = 0; i < o.rounds; ++i) {
            const auto& input = inputs[i % inputs.size()];
            const auto full = [&] {
                baseline.add(model.rollout_chain(work, input, {opt.k, 0, opt.temperature}));
            };
            if (i % 2 == 0) full();
            stopped.add(model.rollout_chain(work, input, opt));
            if (i % 2 != 0) full();
        }
        const double base = baseline.elapsed_ms / double(o.rounds);
        const double mean = stopped.elapsed_ms / double(o.rounds);
        std::cout << "K=6 T=" << opt.temperature << " p_min=" << opt.p_min_threshold
                  << " avg_length=" << stopped.average_length()
                  << " avg_evaluated=" << double(stopped.evaluated) / double(o.rounds)
                  << " mean=" << mean << " ms  saved=" << base - mean
                  << " ms  speedup=" << base / mean << "x\n";
    }
    std::cout << "checksum=" << checksum << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        run(parse(argc, argv));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
