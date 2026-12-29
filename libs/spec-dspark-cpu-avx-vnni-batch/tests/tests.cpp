// SPDX-License-Identifier: MIT
#include <dspark/dspark.hpp>
#include "kernels.hpp"
#include "pool.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

std::size_t allocation_count() noexcept;

namespace {
using namespace dspark;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error("Check failed at line " \
    DSPARK_STR(__LINE__) " in " #expr); } while (false)
#define DSPARK_STR_(x) #x
#define DSPARK_STR(x) DSPARK_STR_(x)

template<class F> void invalid(F f) {
    try { f(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Expected invalid_argument");
}

State sample(int offset = 0) {
    State x{};
    for (std::size_t i = 0; i < hidden; ++i)
        x[i] = std::sin(float(i) * (0.013f + float(offset) * 0.031f));
    return x;
}

PoolConfig team() { return {std::min<std::size_t>(4, available_cpus().size())}; }

double cosine(std::span<const float> x, std::span<const float> y) {
    CHECK(x.size() == y.size());
    double xx = 0, yy = 0, xy = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        xx += double(x[i]) * x[i];
        yy += double(y[i]) * y[i];
        xy += double(x[i]) * y[i];
    }
    return xy / std::sqrt(xx * yy);
}

void parity(Backend backend, ModelConfig config = {}) {
    DraftModel model(config);
    DraftWorkspace ref({1}, Backend::scalar), simd(team(), backend);
    CHECK(simd.backend() == backend);
    for (int i : {0, 3}) {
        const auto input = sample(i);
        const auto a = model.step(ref, input, 8), b = model.step(simd, input, 8);
        const auto similarity = cosine(ref.logits(), simd.logits());
        std::cout << name(backend) << " cosine=" << similarity << " top1=" << b.top[0].token_id << '\n';
        CHECK(similarity >= 0.9995);
        CHECK(a.top[0].token_id == b.top[0].token_id);
        CHECK(std::abs(a.top1_prob() - b.top1_prob()) < 1e-5f);
    }
}

void mixed() {
    const ModelConfig config{2, 4097, Format::iq1_s, Format::bf16, Format::q8_0};
    parity(supported(Backend::avx2) ? Backend::avx2 : Backend::scalar, config);
    if (supported(Backend::vnni)) parity(Backend::vnni, config);
}

void kernels() {
    std::uint32_t seed = 18;
    State input = sample();
    input[0] = 0;
    std::fill_n(input.begin() + 32, 32, 0.0f);
    std::fill_n(input.begin() + 64, 32, -1.0f);
    std::fill_n(input.begin() + 96, 32, 1.0f);
    detail::Activations x;
    x.prepare(input.data(), width, true);
    CHECK(x.scales[1] == 0 && x.q8[64] == -127 && x.q8[96] == 127);
    for (auto format : {Format::q8_0, Format::iq1_s, Format::bf16}) {
        detail::Matrix m(format, 9, width, seed);
        if (format == Format::q8_0) {
            std::fill_n(m.q8.begin() + width + 64, 32, std::int8_t(-127));
            std::fill_n(m.q8.begin() + width + 96, 32, std::int8_t(127));
        }
        std::array<float, 9> reference{};
        detail::scalar(m, x, reference.data(), 1, 8);
        if (format == Format::q8_0) {
            double dot = 0;
            for (std::size_t i = 0; i < width; ++i)
                dot += double(x.q8[i]) * x.scales[i / 32] * m.q8[width + i] * m.scales[(width + i) / 32];
            CHECK(std::abs(dot - reference[1]) < 1e-5);
        }
        for (auto b : {Backend::scalar, Backend::avx2, Backend::vnni}) {
            if (!supported(b)) continue;
            std::array<float, 9> got{};
            detail::kernel(b)(m, x, got.data(), 1, 8);
            CHECK(got[0] == 0 && got[8] == 0);
            for (unsigned row = 1; row < 8; ++row)
                CHECK(std::abs(got[row] - reference[row]) < 1e-5f);
        }
    }
}

void topk() {
    DraftModel model({1, max_vocab});
    DraftWorkspace work(team());
    const auto result = model.step(work, sample(), 8, 0.75f);
    const auto logits = work.logits();
    CHECK(logits.size() == max_vocab && result.count == 8);
    std::vector<std::size_t> ids(max_vocab);
    std::iota(ids.begin(), ids.end(), 0);
    std::stable_sort(ids.begin(), ids.end(), [&](auto a, auto b) { return logits[a] > logits[b]; });
    double z = 0;
    for (float v : logits) z += std::exp(double(v) / 0.75);
    for (std::size_t i = 0; i < result.count; ++i) {
        const auto& c = result.top[i];
        CHECK(c.token_id == int(ids[i]));
        CHECK(c.logit == logits[ids[i]]);
        const auto lp = double(c.logit) / 0.75 - std::log(z);
        CHECK(std::abs(c.probability - std::exp(lp)) < 1e-7);
        CHECK(std::abs(c.logprob - lp) < 1e-6);
    }
    const auto ties = model.step(work, State{}, 8);
    CHECK(ties.top1_prob() == 1.0f / max_vocab);
    for (std::size_t i = 0; i < 8; ++i) CHECK(ties.top[i].token_id == int(i));
}

void chain(std::size_t k) {
    DraftModel model;
    DraftWorkspace multi(team()), one({1});
    auto input = sample();
    const auto a = model.rollout_chain(multi, input, {k});
    const auto b = model.rollout_chain(multi, input, {k});
    CHECK(a.length == k && a.evaluated == k && a.skipped == 0 && b.length == k);
    for (std::size_t i = 0; i < k; ++i) {
        const auto& token = a.tokens[i];
        const auto next = model.step(one, input);
        CHECK(token.token_id == b.tokens[i].token_id);
        CHECK(token.probability == b.tokens[i].probability);
        CHECK(token.token_id == next.top[0].token_id);
        CHECK(token.logprob == next.top[0].logprob);
        model.next_input(one, token.token_id, input);
    }
}

void stop() {
    DraftModel model;
    DraftWorkspace work(team());
    const auto input = sample();
    const auto full = model.rollout_chain(work, input, {6, 0});
    const auto short_run = model.rollout_chain(work, input, {6, 0.99f});
    CHECK(full.length == 6 && full.evaluated == 6);
    CHECK(short_run.length == 0 && short_run.evaluated == 1 && short_run.skipped == 5);
    const auto same = model.rollout_chain(work, input, {6, full.tokens[0].probability});
    CHECK(same.length >= 1);
    RolloutStats stats;
    stats.add(full);
    stats.add(short_run);
    CHECK(stats.rounds == 2 && stats.average_length() == 3 && stats.evaluated == 7);
    CHECK(stats.skipped == 5 && stats.estimated_saved_ms == short_run.elapsed_ms * 5);
    bool partial = false;
    for (int i = 0; i < 8 && !partial; ++i) {
        const auto state = sample(i);
        const auto all = model.rollout_chain(work, state, {6});
        for (std::size_t j = 1; j < 5; ++j) {
            if (all.tokens[j].probability >= all.tokens[0].probability) continue;
            auto clipped = model.rollout_chain(work, state, {6, all.tokens[0].probability});
            CHECK(clipped.length == j && clipped.evaluated == j + 1 && clipped.skipped == 5 - j);
            partial = true;
            break;
        }
    }
    CHECK(partial);
}

void tree() {
    DraftModel model;
    DraftWorkspace work(team());
    const auto root = sample();
    for (std::size_t branches : {2u, 3u}) {
        const auto result = model.rollout_tree(work, root, {branches, 16, 0.75f});
        CHECK(result.size == 16);
        std::vector<State> states(result.size);
        for (std::size_t i = 0; i < result.size; i += branches) {
            const auto parent = int(i / branches) - 1;
            const auto& input = parent < 0 ? root : states[std::size_t(parent)];
            const auto expected = model.step(work, input, branches, 0.75f);
            double prob = 0;
            for (std::size_t j = 0; j < branches && i + j < result.size; ++j) {
                const auto n = i + j;
                CHECK(result.parent_idx[n] == parent && parent < int(n));
                CHECK(result.token_id[n] == expected.top[j].token_id);
                CHECK(std::isfinite(result.logprob[n]) && result.logprob[n] <= 0);
                CHECK(result.logprob[n] == expected.top[j].logprob);
                if (j) CHECK(result.token_id[n] != result.token_id[n - 1]);
                prob += std::exp(result.logprob[n]);
                model.next_input(work, result.token_id[n], states[n]);
            }
            CHECK(prob <= 1.000001);
        }
        CHECK(states[0] != states[1]);
        CHECK(model.rollout_tree(work, root, {branches, 1}).size == 1);
    }
}

void affinity() {
    std::array<unsigned, 20> desktop{};
    std::iota(desktop.begin(), desktop.end(), 0u);
    const auto workers = plan_affinity(desktop, {0, 4});
    CHECK(workers.size() == 16 && workers.back() == 15);
    const std::array<unsigned, 4> sparse{1, 3, 6, 7};
    CHECK(plan_affinity(sparse, {2, 1}) == std::vector<unsigned>({1, 3}));
    invalid([&] { plan_affinity(sparse, {0, 4}); });
    invalid([&] { plan_affinity(sparse, {4, 1}); });
    invalid([&] { plan_affinity(std::array<unsigned, 2>{3, 3}, {}); });
    invalid([&] { plan_affinity(std::array<unsigned, 1>{~0u}, {}); });

    const auto allowed = available_cpus();
    const std::size_t reserve = allowed.size() > 2 ? 1 : 0;
    PoolConfig config{std::min<std::size_t>(4, allowed.size() - reserve), reserve};
    detail::Pool pool(config);
    const auto cpus = pool.cpus();
    CHECK(cpus.size() == config.threads);
    CHECK(std::equal(cpus.begin(), cpus.end(), allowed.begin()));
    std::atomic<bool> correct{true};
    std::atomic<std::size_t> count{0};
    {
        detail::Pin pin(cpus.front());
        pin.check();
        pool.parallel_for(4097, [&](std::size_t first, std::size_t end) {
#if defined(_WIN32)
            const unsigned id = GetCurrentProcessorNumber();
#else
            const auto id = static_cast<unsigned>(sched_getcpu());
#endif
            if (std::find(cpus.begin(), cpus.end(), id) == cpus.end()) correct.store(false);
            count.fetch_add(end - first);
        });
    }
    CHECK(correct.load() && count.load() == 4097);
    CHECK(available_cpus() == allowed);
    DraftWorkspace work(config);
    DraftModel model;
    model.step(work, sample());
    CHECK(available_cpus() == allowed);
}

void dispatch_stress() {
    detail::Pool pool(team());
    const detail::Pin pin(pool.cpus().front());
    pin.check();
    std::array<std::atomic<unsigned>, 273> slots{};
    for (unsigned job = 1; job <= 4000; ++job) {
        const auto rows = job * 103 % slots.size();
        pool.parallel_for(rows, [&, job](std::size_t begin, std::size_t end) {
            for (auto i = begin; i < end; ++i) slots[i].fetch_add(job, std::memory_order_relaxed);
        });
        for (std::size_t i = 0; i < slots.size(); ++i)
            CHECK(slots[i].exchange(0, std::memory_order_relaxed) == (i < rows ? job : 0));
    }
}

void allocations() {
    DraftModel model({2, 4096, Format::iq1_s, Format::bf16, Format::q8_0});
    DraftWorkspace work(team());
    auto input = sample();
    auto baseline = allocation_count();
    void* probe = ::operator new(4);
    ::operator delete(probe);
    CHECK(allocation_count() == baseline + 1);
    baseline = allocation_count();
    for (int i = 0; i < 2; ++i) {
        auto s = model.step(work, input, 8);
        model.next_input(work, s.top[0].token_id, input);
        CHECK(model.rollout_chain(work, input, {8}).length == 8);
        CHECK(model.rollout_chain(work, input, {6, 0.99f}).evaluated == 1);
        CHECK(model.rollout_tree(work, input, {3}).size == 16);
    }
    const auto delta = allocation_count() - baseline;
    std::cout << "Hot-path new calls=" << delta << '\n';
    CHECK(delta == 0);
}

void bounds() {
    invalid([] { DraftModel m({0}); });
    invalid([] { DraftModel m({3}); });
    invalid([] { DraftModel m({1, min_vocab - 1}); });
    invalid([] { DraftModel m({1, max_vocab + 1}); });
    invalid([] { DraftWorkspace w({1}, static_cast<Backend>(99)); });
    if (!supported(Backend::vnni)) invalid([] { DraftWorkspace w({1}, Backend::vnni); });
    DraftWorkspace work(team());
    DraftModel model;
    auto input = sample();
    CHECK(work.logits().empty());
    CHECK(work.backend() == (supported(Backend::vnni) ? Backend::vnni :
                             supported(Backend::avx2) ? Backend::avx2 : Backend::scalar));
    invalid([&] { model.next_input(work, 0, input); });
    invalid([&] { model.step(work, input, 0); });
    invalid([&] { model.step(work, input, 9); });
    invalid([&] { model.step(work, input, 2, 0); });
    invalid([&] { model.rollout_chain(work, input, {3}); });
    invalid([&] { model.rollout_chain(work, input, {9}); });
    invalid([&] { model.rollout_chain(work, input, {5, -1}); });
    invalid([&] { model.rollout_chain(work, input, {5, std::numeric_limits<float>::quiet_NaN()}); });
    invalid([&] { model.rollout_tree(work, input, {1}); });
    invalid([&] { model.rollout_tree(work, input, {4}); });
    invalid([&] { model.rollout_tree(work, input, {2, 0}); });
    invalid([&] { model.rollout_tree(work, input, {3, 17}); });
    model.step(work, input);
    invalid([&] { model.next_input(work, -1, input); });
    invalid([&] { model.next_input(work, int(min_vocab), input); });
    input[12] = std::numeric_limits<float>::infinity();
    const auto mask = available_cpus();
    invalid([&] { model.step(work, input); });
    CHECK(available_cpus() == mask);
}

int run(std::string_view test) {
    if (test == "avx2" || test == "vnni") {
        const Backend backend = test == "vnni" ? Backend::vnni : Backend::avx2;
        if (!supported(backend)) {
            std::cout << name(backend) << " unavailable on this CPU\n";
            return 77;
        }
        parity(backend);
    } else if (test == "mixed") mixed();
    else if (test == "kernels") kernels();
    else if (test == "topk") topk();
    else if (test == "chain4") chain(4);
    else if (test == "chain6") chain(6);
    else if (test == "chain8") chain(8);
    else if (test == "stop") stop();
    else if (test == "tree") tree();
    else if (test == "affinity") affinity();
    else if (test == "dispatch_stress") dispatch_stress();
    else if (test == "allocations") allocations();
    else if (test == "bounds") bounds();
    else throw std::invalid_argument("Unknown test");
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc == 2 ? argv[1] : "");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
