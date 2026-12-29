// SPDX-License-Identifier: MIT
#include "markov_prefetch/trace.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

std::size_t allocation_count() noexcept;

namespace {
using namespace markov_prefetch;
using Set = std::initializer_list<Expert>;

#define CHECK(...) do { if (!(__VA_ARGS__)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed " + #__VA_ARGS__); } while (false)

template<class F>
void rejects(F action) {
    try {
        action();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("expected rejection");
}

double probability(std::span<const Candidate> ranked, Expert id) {
    for (const auto& c : ranked)
        if (c.expert == id) return c.probability;
    return 0.0;
}

void union_identity() {
    Predictor model({3, 32, 4, 1.0});
    for (unsigned d : {1u, 2u}) {
        for (Expert id = 0; id < 16; ++id) {
            for (int i = 0; i < 32; ++i) {
                const Expert e = i <= id ? 29 : 30;
                model.observe(0, d, Set{id}, Set{e, 31});
            }
        }
        std::vector<Expert> active;
        long double miss = 1;
        for (Expert m = 1; m <= 8; ++m) {
            // Two routes per token, with overlap starting at token 2.
            active.push_back(0);
            active.push_back(m);
            if (m == 1) miss *= 31.0L / 32;
            miss *= 1 - (m + 1) / 32.0L;
            const auto scores = model.rank(0, d, active);
            CHECK(scores.size() == 3);
            CHECK(scores.front().target == d);
            CHECK(std::abs(probability(scores, 29) - (1 - miss)) < 5e-16L);
            CHECK(probability(scores, 31) == 1.0);
            CHECK(std::is_sorted(scores.begin(), scores.end(), [](auto a, auto b) {
                return a.probability > b.probability;
            }));
        }
        CHECK(model.rank(0, d, Set{0, 0}, 1).front().expert == 31);
        CHECK(model.rank(0, d, Set{0}, 0).empty());
        CHECK(model.rank(0, d, {}).empty());
        CHECK(model.rank(0, d, Set{18}).empty());
    }
}

void stability() {
    const Set from{0, 1, 2, 3, 4, 5, 6, 7};
    Predictor tiny({2, 12, 2, 1e-20});
    tiny.observe(0, 1, from, Set{10});
    tiny.observe(0, 1, from, Set{11});
    const auto scores = tiny.rank(0, 1, from);
    CHECK(std::abs(probability(scores, 10) / 8e-20 - 1) < 1e-14);
    CHECK(probability(scores, 11) == 1);
    CHECK(probability(scores, 9) == 0);

    constexpr double epsilon = 0x1p-40;
    Predictor almost({2, 12, 2, epsilon});
    almost.observe(0, 1, from, Set{10});
    almost.observe(0, 1, from, Set{11});
    const double p = probability(almost.rank(0, 1, Set{0}), 11);
    CHECK(p < 1 && std::abs(p - 1 / (1 + epsilon)) < 2e-16);
    CHECK(probability(almost.rank(0, 1, from), 11) == 1);
}

void lookahead() {
    // L1 always routes to the same ID. Only L0 distinguishes the two L2 regimes.
    Predictor model({3, 8, 2, 1.0});
    for (Expert e : Set{0, 1}) {
        model.observe(0, 1, Set{e}, Set{2});
        model.observe(1, 1, Set{2}, Set{e});
        model.observe(0, 2, Set{e}, Set{e});
    }
    const auto evaluate = [&](Lookahead mode) {
        ScheduleConfig policy;
        policy.max_prefetch_experts_per_layer = 1;
        policy.lookahead = mode;
        Scheduler sched(model, policy);
        for (int i = 0; i < 32; ++i) {
            const auto e = static_cast<Expert>(i % 2);
            sched.begin_layer(0, Set{e});
            if (mode == Lookahead::two) sched.schedule(model);
            sched.begin_layer(1, Set{2});
            if (mode == Lookahead::one) sched.schedule(model);
            sched.begin_layer(2, Set{e});
            sched.finish_batch();
        }
        return sched.metrics();
    };
    const auto one = evaluate(Lookahead::one);
    const auto two = evaluate(Lookahead::two);
    CHECK(one.issued == 32 && two.issued == 32);
    CHECK(one.prefetch_hits == 16 && two.prefetch_hits == 32);
    CHECK(one.stall_saved_ms == 8 && two.stall_saved_ms == 32);
}

void bounded() {
    Predictor model({3, 6, 2, 1.0});
    for (int i = 0; i < 8; ++i) model.observe(0, 1, Set{0}, Set{1, 2});
    model.observe(0, 1, Set{0}, Set{3, 4});
    const auto top = model.rank(0, 1, Set{0});
    CHECK(top.size() == 2 && top[0].expert == 1 && top[1].expert == 2);
    CHECK(std::abs(top[0].probability - 8.0 / 9) < 1e-15);
    CHECK(model.rank(1, 1, Set{0}).empty() && model.rank(0, 2, Set{0}).empty());
    std::array<std::uint8_t, 6> blocked{0, 1};
    CHECK(model.rank(0, 1, Set{0}, 1, blocked).front().expert == 2);
    rejects([&] { model.rank(1, 2, Set{0}); });
    rejects([&] { model.rank(0, 0, Set{0}); });
    rejects([&] { model.rank(0, 1, Set{6}); });
    rejects([&] { model.rank(0, 1, Set{1}, 1, std::span(blocked).first(5)); });
    rejects([&] { model.observe(0, 1, Set{0, 0}, Set{1}); });
    rejects([&] { model.observe(0, 1, Set{0}, Set{1, 1}); });
    rejects([&] { model.observe(0, 1, Set{0}, Set{6}); });
    rejects([] { Predictor invalid({2, 4, 5}); });
    rejects([] { Predictor invalid({2, 4, 2, std::numeric_limits<double>::quiet_NaN()}); });
    CHECK(model.rank(0, 1, Set{0}).front().expert == 1);
}

void aging() {
    for (unsigned d : {1u, 2u}) {
        Predictor fast({3, 8, 1, 0.8});
        Predictor slow({3, 8, 1, 0.999});
        for (Predictor* model : {&fast, &slow}) {
            for (int i = 0; i < 100; ++i) model->observe(0, d, Set{2}, Set{3});
            CHECK(model->rank(0, d, Set{2}).front().expert == 3);
            for (int i = 0; i < 4; ++i) model->observe(0, d, Set{2}, Set{5});
        }
        CHECK(slow.rank(0, d, Set{2}).front().expert == 3);
        const auto shifted = fast.rank(0, d, Set{2});
        CHECK(shifted.size() == 1 && shifted.front().expert == 5);
        CHECK(shifted.front().probability > 0.59);
        for (int i = 0; i < 16; ++i) fast.observe(0, d, Set{2}, Set{5});
        CHECK(fast.rank(0, d, Set{2}).front().probability > 0.98);

        // With only one challenger slot, a one-off coactivation must not
        // repeatedly evict the new frequent expert while it gains weight.
        Predictor crowded({3, 16, 1, 0.9});
        for (int i = 0; i < 40; ++i) crowded.observe(0, d, Set{0}, Set{1});
        for (Expert noise = 3; noise < 11; ++noise)
            crowded.observe(0, d, Set{0}, Set{2, noise});
        CHECK(crowded.rank(0, d, Set{0}).front().expert == 2);
    }
}

void scheduling() {
    Predictor model({4, 16, 8, 1.0});
    model.observe(0, 1, Set{0}, Set{1, 2, 3});
    model.observe(0, 2, Set{0}, Set{3});
    model.observe(1, 1, Set{3}, Set{3, 4, 5, 6});
    model.observe(1, 2, Set{3}, Set{7, 8});
    ScheduleConfig policy;
    policy.max_prefetch_experts_per_layer = 4;
    policy.bytes_per_expert = 1024;
    policy.max_prefetch_bytes_per_layer = 4095;
    Scheduler sched(model, policy);
    sched.set_residency(1, 1, Residency::ram);
    sched.set_residency(1, 2, Residency::vram);
    rejects([&] { sched.schedule(model); });
    sched.begin_layer(0, Set{0, 0});
    const auto first = sched.schedule(model);
    CHECK(first.size() == 2);
    CHECK(first[0].candidate == Candidate{1, 3, 1});
    CHECK(first[1].candidate == Candidate{2, 3, 1});
    CHECK(sched.schedule(model).empty());
    rejects([&] { sched.begin_layer(0, Set{0}); });
    rejects([&] { sched.begin_layer(1, Set{16}); });
    CHECK(sched.begin_layer(1, Set{1, 2, 3, 3}).empty());
    const auto next = sched.schedule(model);
    CHECK(next.size() == 3);
    CHECK(next[0].candidate == Candidate{2, 4, 1});
    CHECK(next[1].candidate == Candidate{2, 5, 1});
    CHECK(next[2].candidate == Candidate{3, 7, 1});
    CHECK(sched.schedule(model).empty());
    CHECK(sched.pending().size() == 4);
    const auto stale = sched.begin_layer(3, Set{7});
    CHECK(stale.size() == 3 && sched.pending().empty());
    for (std::size_t i = 0; i < stale.size(); ++i) {
        CHECK(stale[i].candidate.target == 2 && stale[i].candidate.expert == 3 + i);
    }
    CHECK(sched.schedule(model).empty());
    CHECK(sched.finish_batch().empty());
    const auto& m = sched.metrics();
    CHECK(m.issued == 5 && m.prefetch_hits == 2 && m.nonresident_demands == 3);
    CHECK(m.cancelled == 3 && m.wasted_bytes == 3072 && m.useful_bytes == 2048);
    CHECK(m.issued == m.prefetch_hits + m.unused + m.cancelled);
    sched.begin_layer(0, Set{0});
    CHECK(sched.schedule(model).size() == 2);
    CHECK(sched.finish_batch().size() == 2);
    CHECK(sched.finish_batch().empty() && m.cancelled == 5);

    policy.max_prefetch_bytes_per_layer = 1023;
    Scheduler disabled(model, policy);
    disabled.begin_layer(0, Set{0});
    CHECK(disabled.schedule(model).empty());
    policy.bytes_per_expert = 0;
    rejects([&] { Scheduler invalid(model, policy); });
    policy.bytes_per_expert = 32;
    policy.min_prob_threshold = 1.01;
    rejects([&] { Scheduler invalid(model, policy); });
}

void accounting() {
    Predictor model({3, 8, 4, 1.0});
    model.observe(0, 1, Set{0}, Set{1, 2});
    model.observe(0, 1, Set{0}, Set{1});
    model.observe(0, 2, Set{0}, Set{3, 4});
    ScheduleConfig policy;
    policy.min_prob_threshold = 0.5;
    policy.waste_penalty_ms = 0.25;
    Scheduler sched(model, policy);
    const auto& m = sched.metrics();
    CHECK(m.hit_rate() == 0 && m.net_stall_reduction() == 0);
    sched.begin_layer(0, Set{0});
    CHECK(sched.schedule(model).size() == 4);
    sched.begin_layer(1, Set{1, 5, 1});
    CHECK(m.issued == m.prefetch_hits + m.unused + m.cancelled + sched.pending().size());
    sched.set_residency(2, 4, Residency::vram);
    sched.begin_layer(2, Set{3, 4});
    CHECK(m.issued == 4 && m.prefetch_hits == 2 && m.unused == 2);
    CHECK(m.nonresident_demands == 4 && m.hit_rate() == 0.5);
    CHECK(m.useful_bytes == 2 * policy.bytes_per_expert && m.wasted_bytes == m.useful_bytes);
    CHECK(m.baseline_stall_ms == 4 && m.stall_saved_ms == 1.5 && m.waste_stall_ms == 0.5);
    CHECK(m.net_stall_reduction() == 0.25);
    policy.min_prob_threshold = 0.51;
    Scheduler stricter(model, policy);
    stricter.begin_layer(0, Set{0});
    CHECK(stricter.schedule(model).size() == 3);
}

void trace_io() {
    const TraceShape shape{8, 5, 64, 8, 4};
    const auto sample = generate_trace(shape);
    CHECK(sample == generate_trace(shape));
    CHECK(sample != generate_trace(shape, {43}));
    for (const auto format : {TraceFormat::binary, TraceFormat::csv}) {
        std::ostringstream out;
        write_trace(out, format, sample);
        std::istringstream in(out.str());
        CHECK(read_trace(in, format) == sample);
        for (const auto& bad : {out.str().substr(0, out.str().size() / 2), out.str() + "0"}) {
            rejects([&] {
                std::istringstream invalid(bad);
                read_trace(invalid, format);
            });
        }
    }
    const Trace large({1, 1, 65536, 1, 2}, {256, 65535});
    std::ostringstream out;
    write_trace(out, TraceFormat::binary, large);
    const std::string bytes = out.str();
    CHECK(bytes.size() == 28 && bytes.substr(0, 4) == "MTP1");
    CHECK(bytes[24] == 0 && bytes[25] == 1 && static_cast<unsigned char>(bytes[27]) == 255);
    std::istringstream csv("1,1,65536,1,2\r\n256,65535\r\n");
    CHECK(read_trace(csv, TraceFormat::csv) == large);
    for (const auto* bad : {"", "1,1,2,0,1\n", "1,1,2,9,1\n", "1,1,2,1,2\n0,0\n",
                            "1,1,2,1,1\n2\n", "1,1,2,1,2\n0\n", "1,1,2,1,1\n1,\n",
                            "1,1,2,1,1\n-1\n", "4294967295,4294967295,2,2,2\n"}) {
        rejects([&] {
            std::istringstream input(bad);
            read_trace(input, TraceFormat::csv);
        });
    }
    rejects([&] { sample.routes(8, 0); });
    rejects([&] { generate_trace(shape, {1, 99, 2}); });
    CHECK(generate_trace({1, 1, 8, 8, 8}).routes(0, 0).size() == 64);
}

void replay_determinism() {
    // The first batch cannot hit. Training must pair routes from the same token.
    const Trace simple({2, 2, 4, 2, 1}, {0, 1, 2, 3, 0, 1, 2, 3});
    Predictor model({2, 4, 4});
    const auto m = replay(simple, model, {});
    CHECK(m.issued == 2 && m.prefetch_hits == 2 && m.nonresident_demands == 8);
    CHECK(model.rank(0, 1, Set{0}).size() == 1);
    CHECK(model.rank(0, 1, Set{0}).front().expert == 2);
    for (unsigned tokens = 1; tokens <= 8; ++tokens) {
        const auto trace = generate_trace({16, 6, 32, tokens, 4});
        Predictor a({6, 32, 6});
        Predictor b({6, 32, 6});
        ScheduleConfig policy;
        policy.max_prefetch_experts_per_layer = tokens;
        const auto first = replay(trace, a, policy);
        CHECK(first == replay(trace, b, policy));
        CHECK(first.prefetch_hits > 0 && first.prefetch_hits <= first.nonresident_demands);
        CHECK(first.issued <= 16 * 5 * tokens);
        CHECK(first.useful_bytes + first.wasted_bytes == first.issued * policy.bytes_per_expert);
        CHECK(first.cancelled == 0 && first.issued == first.unused + first.prefetch_hits);
    }
}

void pareto() {
    const Trace trace({3, 2, 4, 1, 1}, {0, 1, 0, 2, 0, 1});
    const ModelConfig model{2, 4, 4, 1};
    const std::array thresholds{0.5, 0.75};
    const std::array budgets{0u, 1u, 2u};
    const auto results = pareto_sweep(trace, model, {}, thresholds, budgets);
    CHECK(results.size() == 6);
    for (const auto& point : results) {
        Predictor predictor(model);
        CHECK(point.metrics == replay(trace, predictor, point.config));
    }
    CHECK(results[0].pareto && results[1].pareto); // Equal points do not dominate each other.
    CHECK(results[2].pareto && results[2].metrics.prefetch_hits == 1);
    CHECK(!results[3].pareto && results[3].metrics.prefetch_hits == 0);
    CHECK(!results[4].pareto && results[4].metrics.unused == 2);
    CHECK(!results[5].pareto);
}

void allocations() {
    Predictor model({5, 256, 16});
    Scheduler sched(model, {});
    const auto trace = generate_trace({8, 5, 256, 8, 8});
    const auto before = allocation_count();
    for (unsigned b = 0; b < 8; ++b) {
        for (Layer l = 0; l < 5; ++l) {
            const auto active = trace.routes(b, l);
            sched.begin_layer(l, active);
            sched.schedule(model);
            for (unsigned d = 1; d <= 2 && d <= l; ++d) {
                for (std::size_t t = 0; t < 64; t += 8) {
                    model.observe(l - d, d, trace.routes(b, l - d).subspan(t, 8), active.subspan(t, 8));
                }
            }
        }
        sched.finish_batch();
    }
    CHECK(allocation_count() == before);
    CHECK(sched.metrics().issued > 0);
}

} // namespace

int main(int argc, char** argv) {
    struct Test { std::string_view name; void (*run)(); };
    constexpr Test tests[] = {
        {"union", union_identity}, {"stability", stability}, {"lookahead", lookahead},
        {"bounded", bounded}, {"aging", aging}, {"scheduling", scheduling},
        {"accounting", accounting}, {"trace", trace_io}, {"replay", replay_determinism},
        {"pareto", pareto}, {"allocations", allocations}
    };
    if (argc != 2) return 2;
    for (const auto& test : tests) {
        if (test.name != argv[1]) continue;
        try {
            test.run();
            return 0;
        } catch (const std::exception& error) {
            std::cerr << test.name << " failed at " << error.what() << '\n';
            return 1;
        }
    }
    return 2;
}
