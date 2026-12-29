#include "spec_suffix/hybrid_draft_router.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using namespace spec_suffix;
using Clock = std::chrono::steady_clock;
using Trace = std::span<const Token>;

constexpr std::size_t length = 32768;
constexpr std::size_t width = 32;
constexpr std::size_t budget = 8;
constexpr std::size_t trials = 5;
constexpr int neural_us = 5;
constexpr int verify_us = 8;

std::vector<Token> make_trace(bool logs, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<Token> result;
    result.reserve(length + 128);
    const auto text = [&](std::string_view s) {
        for (char c : s) {
            result.push_back(static_cast<unsigned char>(c));
        }
    };
    while (result.size() < length) {
        const Token key = 256 + static_cast<Token>(rng() % 32);
        if (logs) {
            text("[worker ");
            result.push_back(key);
            text("] event=");
            text(rng() % 5 ? "update" : "remove");
            text(" request=");
            result.push_back(static_cast<Token>(rng()));
            text(" status=");
            text(rng() % 8 ? "ok" : "retry");
            text(" elapsed=");
            result.push_back(512 + static_cast<Token>(rng() % 1000));
            text("ms\n");
        } else {
            text("if (slots[");
            result.push_back(key);
            text("].active) {\n    ");
            text(rng() % 3 ? "commit(" : "revert(");
            text("slots[");
            result.push_back(key);
            text("].value);\n}\n");
        }
    }
    result.resize(length);
    return result;
}

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

template<class Run>
double ns_per_token(Run run) {
    run(); // pre-touch storage and warm up the code
    std::array<double, trials> samples{};
    for (double& sample : samples) {
        const auto start = Clock::now();
        run();
        sample = seconds_since(start) * 1.0e9 / static_cast<double>(length);
    }
    std::ranges::sort(samples);
    return samples[trials / 2];
}

void index_latency(Trace stream, Trace probes) {
    SuffixAutomaton sam(length);
    std::uint64_t checksum = 0;
    const auto probe = [&](Trace history) {
        const auto result = sam.query(history.last((std::min)(history.size(), width)), budget);
        checksum += result.match_len + result.frequency;
        if (!result.tokens.empty()) {
            checksum += result.tokens.back();
        }
    };

    const double extend = ns_per_token([&] {
        sam.reset();
        for (Token token : stream) {
            sam.extend(token);
        }
        checksum += sam.state_count();
    });
    const double query = ns_per_token([&] {
        for (std::size_t i = 1; i <= probes.size(); ++i) {
            probe(probes.first(i));
        }
    });
    const double online = ns_per_token([&] {
        sam.reset();
        for (Token token : stream) {
            sam.extend(token);
            probe(sam.history());
        }
    });
    std::printf("  ns/token  extend %.1f  query %.1f  online extend+query %.1f\n",
                extend, query, online);
    std::printf("  index     %zu bytes  %zu states  checksum %llu\n", sam.storage_bytes(),
                sam.state_count(), static_cast<unsigned long long>(checksum));
}

void simulate(int microseconds) {
    const auto deadline = Clock::now() + std::chrono::microseconds(microseconds);
    while (Clock::now() < deadline) {
    }
}

struct Replay {
    double tokens_per_second;
    Telemetry stats;
};

Replay replay(Trace stream, bool hybrid) {
    SuffixAutomaton sam(length);
    RouterConfig config;
    config.max_match_len = width;
    config.blend = true;
    config.neural_us_per_token = neural_us;

    // Use the same target-derived predictions on both paths. One deliberate
    // mismatch per eleven positions makes rejection handling reproducible.
    const NeuralDrafter neural = [stream](Trace context, Trace prefix, std::span<Token> out) {
        simulate(neural_us * static_cast<int>(out.size()));
        for (std::size_t i = 0; i < out.size(); ++i) {
            const auto position = context.size() + prefix.size() + i;
            out[i] = stream[position] ^ static_cast<Token>(position % 11 == 7);
        }
        return out.size();
    };
    HybridDraftRouter router(config, neural);
    std::array<Token, budget> output{};
    const auto start = Clock::now();
    for (std::size_t pos = 0; pos < stream.size();) {
        const auto expected = stream.subspan(pos);
        const auto out = std::span(output).first((std::min)(budget, expected.size()));
        const Trace proposed = hybrid ? router.draft(sam, out).tokens
                                      : out.first(neural(stream.first(pos), {}, out));
        simulate(verify_us);
        std::size_t accepted = 0;
        while (accepted < proposed.size() && proposed[accepted] == expected[accepted]) {
            ++accepted;
        }
        // Commit one verifier correction or bonus token whenever one remains.
        const auto emitted = (std::min)(expected.size(), accepted + 1);
        if (hybrid) {
            for (Token token : expected.first(emitted)) {
                sam.extend(token);
            }
            router.finish(accepted, emitted);
        }
        pos += emitted;
    }
    const double seconds = seconds_since(start);
    if (hybrid && router.telemetry().emitted != stream.size()) {
        throw std::runtime_error("incomplete hybrid replay");
    }
    return {static_cast<double>(stream.size()) / seconds, router.telemetry()};
}

void run(bool logs) {
    const auto stream = make_trace(logs, 47);
    const auto probes = make_trace(logs, 73);
    std::printf("%s\n", logs ? "log" : "code");
    index_latency(stream, probes);
    std::array<Replay, trials> baseline{};
    std::array<Replay, trials> hybrid{};
    for (std::size_t i = 0; i < trials; ++i) {
        baseline[i] = replay(stream, false);
        hybrid[i] = replay(stream, true);
    }
    std::ranges::sort(baseline, {}, &Replay::tokens_per_second);
    std::ranges::sort(hybrid, {}, &Replay::tokens_per_second);
    const double neural_rate = baseline[trials / 2].tokens_per_second;
    const auto& [rate, stats] = hybrid[trials / 2];
    std::printf("  tok/s     neural %.0f  hybrid %.0f  speedup %.2fx\n",
                neural_rate, rate, rate / neural_rate);
    std::printf("  hybrid    hits %.2f%%  accepted suffix %.2f  neural %.2f  estimated saved %.0f us\n",
                stats.suffix_hit_ratio() * 100.0, stats.suffix.mean_accepted(),
                stats.neural.mean_accepted(), stats.saved_us);
}

} // namespace

int main() {
    std::printf("Median of %zu runs, %zu tokens, window %zu, budget %zu\n", trials, length, width, budget);
    std::printf("Simulated neural %d us/token, verifier %d us/round\n", neural_us, verify_us);
    run(false);
    run(true);
}
