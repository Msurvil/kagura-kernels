// SPDX-License-Identifier: MIT
#include "sampler_warp/sampler.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <new>
#include <source_location>
#include <string_view>
#if defined(_WIN32)
#include <malloc.h>
#endif

// The test executable is single-threaded. Count all replaceable allocation
// functions, including aligned and nothrow forms, during the measured region.
namespace allocation_probe {
bool active = false;
std::size_t calls = 0;

void* allocate(std::size_t n, std::size_t alignment = 0) {
    if (active) {
        ++calls;
    }
    n = std::max(n, std::size_t{1});
    void* ptr;
    if (alignment) {
#if defined(_WIN32)
        ptr = _aligned_malloc(n, alignment);
#else
        ptr = std::aligned_alloc(alignment, ((n + alignment - 1) / alignment) * alignment);
#endif
    } else {
        ptr = std::malloc(n);
    }
    if (!ptr) {
        throw std::bad_alloc{};
    }
    return ptr;
}
void release_aligned(void* p) noexcept {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace allocation_probe

void* operator new(std::size_t n) { return allocation_probe::allocate(n); }
void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return allocation_probe::allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
    try { return ::operator new(n); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t n, const std::nothrow_t& t) noexcept {
    return ::operator new(n, t);
}
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    try { return ::operator new(n, a); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t& t) noexcept {
    return ::operator new(n, a, t);
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { allocation_probe::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { allocation_probe::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::align_val_t a, const std::nothrow_t&) noexcept {
    ::operator delete(p, a);
}
void operator delete[](void* p, std::align_val_t a, const std::nothrow_t&) noexcept {
    ::operator delete(p, a);
}

namespace {
using namespace sampler_warp;

#define CHECK(condition) do { if (!(condition)) { \
    std::cerr << "Check failed on line " << __LINE__ << "  " << #condition << '\n'; \
    std::exit(EXIT_FAILURE); \
} } while (false)

constexpr float inf = std::numeric_limits<float>::infinity();
constexpr float nan_value = std::numeric_limits<float>::quiet_NaN();

void close(double actual, double expected,
           std::source_location caller = std::source_location::current()) {
    if (!(std::abs(actual - expected) <= 1e-12)) {
        std::cerr << "Mismatch on line " << caller.line() << ", got " << actual
                  << ", expected " << expected << '\n';
        std::exit(EXIT_FAILURE);
    }
}

void ids(const SamplerWorkspace& ws, std::initializer_list<TokenId> expected) {
    const auto c = ws.candidates();
    CHECK(c.size() == expected.size());
    CHECK(std::equal(c.begin(), c.end(), expected.begin(),
                     [](Candidate candidate, TokenId id) { return candidate.token_id == id; }));
}

void philox() {
    constexpr Philox::Counter zero{0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8};
    constexpr std::uint32_t ones = 0xffffffffu;
    static_assert(Philox::block({}, {}) == zero);
    static_assert(Philox::block({ones, ones, ones, ones}, {ones, ones}) ==
                  Philox::Counter{0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd});
    static_assert(Philox::block({0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344},
                                {0xa4093822, 0x299f31d0}) ==
                  Philox::Counter{0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1});

    Philox a, b, c;
    CHECK(std::bit_cast<std::uint32_t>(a.uniform_float()) == 0x3ecc4fd0u);
    CHECK(std::bit_cast<std::uint64_t>(b.uniform_double()) == 0x3fd989fa35785a70ULL);
    CHECK(a.next_u32() == zero[1]);
    CHECK(a.next_u32() == b.next_u32());
    CHECK(a.uniform_double() == b.uniform_double()); // straddles two blocks
    CHECK(a.next_u32() == Philox::block({1, 0, 0, 0}, {})[1]);
    for (const auto word : zero) {
        CHECK(c.next_u32() == word);
    }
    CHECK(c.next_u32() == 0xf8e4cca4u);
    Philox carry(0x12345678abcdef12ULL, 0x1122334455667788ULL, ones);
    for (int i = 0; i < 4; ++i) {
        (void)carry.next_u32();
    }
    const auto block = Philox::block({0, 1, 0x55667788, 0x11223344}, {0xabcdef12, 0x12345678});
    for (auto word : block) {
        CHECK(carry.next_u32() == word);
    }
    auto copy = c;
    for (int i = 0; i < 10000; ++i) {
        const float f = c.uniform_float();
        const double d = c.uniform_double();
        CHECK(f >= 0 && f < 1 && f == copy.uniform_float());
        CHECK(d >= 0 && d < 1 && d == copy.uniform_double());
    }
}

void greedy() {
    SamplerWorkspace ws(6);
    Philox rng, reference;
    SamplingParams p;
    p.temperature = 0;
    p.xtc_probability = 0.5;
    const std::array logits{nan_value, -inf, -2.f, -1.f, -1.f, -3.f};
    const auto s = ws.sample(logits, {}, p, rng);
    CHECK(s.token_id == 3 && s.probability == 1 && s.logprob == 0);
    ids(ws, {3});
    p.penalties.presence_penalty = 1.0;
    CHECK(ws.sample(logits, std::array<TokenId, 1>{3}, p, rng).token_id == 4);
    CHECK(ws.reset(std::array{0.f, 1.f, 1.f, 2.f}));
    ws.top_k(3);
    ws.penalties(std::array<TokenId, 1>{3}, p.penalties);
    ws.temperature(0);
    ids(ws, {1}); // tie after reordering
    CHECK(rng.next_u32() == reference.next_u32());
}

void temperature() {
    SamplerWorkspace ws(3);
    Philox rng;
    CHECK(ws.reset(std::array{1000.f, 1002.f}));
    ws.temperature(2.0);
    close(ws.candidates()[1].logit, 501.0);
    const auto s = ws.draw(rng);
    const double expected = (s.token_id == 0 ? 1.0 : std::exp(1.0)) / (1 + std::exp(1.0));
    close(s.probability, expected);
    close(s.logprob, std::log(expected));
    ws.temperature(0.01);
    CHECK(ws.draw(rng).token_id == 1);
    CHECK(ws.reset(std::array{1e30f, 2e30f, 2e30f}));
    ws.temperature(1e-300);
    const auto tiny = ws.draw(rng);
    CHECK(tiny.token_id != 0 && tiny.probability == 0.5);
}

void penalties() {
    SamplerWorkspace ws(4);
    const std::array<TokenId, 5> history{2, 0, 0, 1, invalid_token};
    const std::array logits{4.f, -2.f, 3.f, 0.f};
    CHECK(ws.reset(logits));
    ws.penalties(history, {2.0, 0.25, 0.75, 4});
    close(ws.candidates()[0].logit, 0.75);
    close(ws.candidates()[1].logit, -5.0);
    close(ws.candidates()[2].logit, 3.0);
    ws.penalties(history, {0.5, -1, -1, 0});
    close(ws.candidates()[0].logit, 0.75);
    CHECK(ws.reset(logits));
    ws.penalties(std::array<TokenId, 1>{3}, {1, 0.5, -1, 100});
    close(ws.candidates()[3].logit, 0.5);
    close(ws.candidates()[0].logit, 4.0);
    CHECK(ws.reset(std::array{-inf, 4.f, 0.f, -inf}));
    ws.penalties(std::array<TokenId, 3>{1, 1, 3}, {2, 1, 1, 3});
    close(ws.candidates()[0].logit, -1.0);
    CHECK(ws.reset(logits));
    ws.penalties(std::array<TokenId, 1>{3}, {1, 1, 0, 1});
    close(ws.candidates()[3].logit, -1.0); // masked ID left no stale counts
}

void dry() {
    SamplerWorkspace ws(5);
    const std::array<float, 5> logits{};
    const std::array<TokenId, 9> history{0, 1, 2, 3, 1, 2, 0, 1, 2};
    CHECK(ws.reset(logits));
    ws.dry(history, {1.5, 2, 2, 9});
    close(ws.candidates()[3].logit, -3.0);
    close(ws.candidates()[0].logit, -1.5);
    CHECK(ws.reset(logits));
    ws.dry(history, {1.5, 2, 2, 5});
    close(ws.candidates()[3].logit, 0);
    close(ws.candidates()[0].logit, -1.5);
    CHECK(ws.reset(logits));
    ws.dry(history, {1.5, 2, 2, 4});
    close(ws.candidates()[0].logit, 0);

    // Compare overlapping and long-window matches with a direct suffix search.
    Philox rng(492);
    std::array<TokenId, 50> seq{};
    for (std::size_t trial = 0; trial < 500; ++trial) {
        for (auto& id : seq) {
            id = static_cast<TokenId>(rng.next_u32() % (1 + trial % 6));
        }
        const std::size_t window = rng.next_u32() % 51;
        const std::size_t allowed = rng.next_u32() % 5;
        const auto h = std::span{seq}.last(window);
        CHECK(ws.reset(logits));
        ws.dry(seq, {0.5, 2.0, allowed, window});
        for (const auto& [id, x] : ws.candidates()) {
            double largest = 0;
            for (std::size_t i = 0; i < window; ++i) {
                if (h[i] != id) {
                    continue;
                }
                std::size_t length = 0;
                while (length < i && h[i - length - 1] == h[window - length - 1]) {
                    ++length;
                }
                if (length >= allowed) {
                    largest = std::max(largest, std::ldexp(0.5, static_cast<int>(length - allowed)));
                }
            }
            CHECK(x == -largest);
        }
    }
    std::array<TokenId, 1500> repeated{};
    CHECK(ws.reset(std::array{2.f}));
    ws.dry(repeated, {1, 2, 2, repeated.size()});
    CHECK(std::isfinite(ws.candidates()[0].logit));
}

void top_k() {
    SamplerWorkspace ws(6);
    CHECK(ws.reset(std::array{1.f, 4.f, 5.f, 4.f, 1.f, 4.f}));
    ws.top_k(0);
    ws.top_k(7);
    CHECK(ws.candidates().size() == 6);
    ws.top_k(3);
    ids(ws, {2, 1, 3});
    ws.top_k(1);
    ids(ws, {2});

    SamplerWorkspace large(257);
    Philox rng(73);
    std::array<float, 257> logits{};
    for (int trial = 0; trial < 6; ++trial) {
        for (std::size_t i = 0; i < logits.size(); ++i) {
            logits[i] = trial == 0 ? static_cast<float>(i) : static_cast<float>(rng.next_u32() % 8);
        }
        if (trial == 1) {
            std::fill(logits.begin(), logits.end(), 1.f);
        }
        logits[15] = nan_value;
        logits[214] = -inf;
        CHECK(large.reset(logits));
        std::vector<TokenId> ordered;
        for (auto c : large.candidates()) {
            ordered.push_back(c.token_id);
        }
        std::stable_sort(ordered.begin(), ordered.end(),
                         [&](TokenId a, TokenId b) { return logits[a] > logits[b]; });
        for (std::size_t k = 1; k < ordered.size(); ++k) {
            CHECK(large.reset(logits));
            large.top_k(k);
            CHECK(large.candidates().size() == k);
            for (std::size_t i = 0; i < k; ++i) {
                CHECK(large.candidates()[i].token_id == ordered[i]);
            }
        }
    }
}

void top_p() {
    SamplerWorkspace ws(4);
    CHECK(ws.reset(std::array{1.f, 2.f, 2.f, 1.f}));
    ws.top_p(0.8);
    ids(ws, {1, 2, 0});
    ws.top_p(0);
    ids(ws, {1});
    CHECK(ws.reset(std::array<float, 4>{}));
    ws.top_p(0.5);
    ids(ws, {0, 1});
    Philox rng;
    close(ws.draw(rng).probability, 0.5);
}

void min_p() {
    SamplerWorkspace ws(4);
    CHECK(ws.reset(std::array{1.f, 3.f, 2.f, 3.f}));
    ws.min_p(0.25);
    ids(ws, {1, 2, 3});
    ws.min_p(1.5);
    ids(ws, {1, 3});
}

void typical_p() {
    // Logits 0, -1 and four at -2 give the second choice the most
    // typical surprisal, followed by the mode.
    SamplerWorkspace ws(6);
    CHECK(ws.reset(std::array{0.f, -1.f, -2.f, -2.f, -2.f, -2.f}));
    ws.typical_p(0.3);
    ids(ws, {1, 0});
    ws.typical_p(0);
    ids(ws, {0});
    CHECK(ws.reset(std::array{0.f, -1.f, -2.f, -2.f, -2.f, -2.f}));
    ws.typical_p(0.1);
    ids(ws, {1});
}

void xtc() {
    SamplerWorkspace ws(4);
    Philox rng;
    CHECK(ws.reset(std::array{1.f, 0.f, 3.f, 2.f}));
    ws.xtc(0.0, 0, rng);
    ids(ws, {0, 1, 2, 3});
    ws.xtc(0.25, 0, rng); // first Philox uniform is about 0.399
    ids(ws, {0, 1, 2, 3});
    ws.xtc(1, 0.2, rng);
    ids(ws, {3, 0, 1});
    const auto s = ws.draw(rng);
    const double denom = 1 + std::exp(-1.0) + std::exp(-2.0);
    close(s.probability, std::exp(s.token_id == 3 ? 0.0 : (s.token_id == 0 ? -1.0 : -2.0)) / denom);
    ws.xtc(1, 0, rng);
    ids(ws, {1});
}

void masks() {
    SamplerWorkspace ws(6);
    Philox rng;
    for (const double t : {0.0, 1.0}) {
        SamplingParams p;
        p.temperature = t;
        auto s = ws.sample(std::array{-inf, nan_value, 5.f, nan_value}, {}, p, rng);
        CHECK(s.token_id == 2 && s.probability == 1.0);
        s = ws.sample(std::array{-inf, nan_value}, {}, p, rng);
        CHECK(s.token_id == invalid_token && s.probability == 0 && s.logprob == -inf);
        CHECK(ws.candidates().empty());
        CHECK(ws.sample({}, {}, p, rng).token_id == invalid_token);
        CHECK(ws.sample(std::array<float, 7>{}, {}, p, rng).token_id == invalid_token);
    }
    CHECK(!ws.reset({}));
    ws.top_k(1);
    ws.top_p(0);
    ws.min_p(2);
    ws.typical_p(0);
    ws.xtc(1, 0, rng);
    CHECK(ws.draw(rng).token_id == invalid_token);

    CHECK(ws.reset(std::array{inf, nan_value, -inf, inf, 1.f, 2.f}));
    ws.typical_p(0.9);
    ids(ws, {0, 3});
    close(ws.draw(rng).probability, 0.5);
    CHECK(ws.reset(std::array{-inf, -1e30f, 1e30f, nan_value}));
    ws.temperature(1e-100);
    ws.min_p(100);
    ws.top_p(-100);
    ws.typical_p(-100);
    ws.xtc(1.0, -1, rng);
    ids(ws, {2});
    CHECK(ws.draw(rng).probability == 1.0);

    // Every stage must preserve support even with aggressive cutoffs.
    for (const auto cutoff : {-1.0, 0.0, 0.01, 0.5, 1.0, 2.0}) {
        CHECK(ws.reset(std::array{nan_value, 0.f, -inf, -1.f, 2.f, 2.f}));
        ws.top_k(4);
        ws.min_p(cutoff);
        ws.typical_p(cutoff);
        ws.top_p(cutoff);
        ws.xtc(1, cutoff, rng);
        const auto s = ws.draw(rng);
        CHECK(s.token_id < 6 && s.token_id != 0 && s.token_id != 2);
        CHECK(s.probability > 0 && s.probability <= 1);
        CHECK(std::isfinite(s.logprob));
    }
}

SamplingParams full_params() {
    SamplingParams p;
    p.penalties = {1.1, 0.2, 0.1, 32};
    p.dry = {0.8, 1.75, 2, 128};
    p.temperature = 0.85;
    p.top_k = 40;
    p.top_p = 0.92;
    p.min_p = 0.05;
    p.typical_p = 0.95;
    p.xtc_probability = 0.4;
    p.xtc_threshold = 0.03;
    return p;
}

void pipeline() {
    SamplerWorkspace a(256), b(256);
    Philox rng_a(21, 32), rng_b(21, 32), inputs(90);
    const auto p = full_params();
    const std::array<TokenId, 7> history{5, 12, 9, 7, 1, 5, 12};
    for (int trial = 0; trial < 100; ++trial) {
        std::array<float, 256> logits{};
        for (auto& x : logits) {
            x = inputs.uniform_float() * 10 - 5;
        }
        const auto s = a.sample(logits, history, p, rng_a);
        CHECK(b.reset(logits));
        b.penalties(history, p.penalties);
        b.dry(history, p.dry);
        b.temperature(p.temperature);
        b.top_k(p.top_k);
        b.top_p(p.top_p);
        b.min_p(p.min_p);
        b.typical_p(p.typical_p);
        b.xtc(p.xtc_probability, p.xtc_threshold, rng_b);
        const auto t = b.draw(rng_b);
        CHECK(s.token_id == t.token_id && s.probability == t.probability && s.logprob == t.logprob);
        CHECK(s.token_id < logits.size());
        double sum = 0;
        double chosen = 0;
        for (const auto& c : b.candidates()) {
            sum += std::exp(c.logit);
            if (c.token_id == s.token_id) {
                chosen = std::exp(c.logit);
            }
        }
        CHECK(chosen > 0.0);
        close(s.probability, chosen / sum);
        close(s.logprob, std::log(chosen / sum));
    }
    CHECK(rng_a.next_u32() == rng_b.next_u32());
}

void allocation() {
    constexpr std::size_t n = 32768;
    SamplerWorkspace ws(n);
    std::vector<float> logits(n);
    Philox rng(183);
    for (auto& x : logits) {
        x = rng.uniform_float() * 6;
    }
    const std::array<TokenId, 8> history{0, 1, 2, 3, 1, 0, 1, 2};
    auto p = full_params();
    allocation_probe::active = true;
    for (int i = 0; i < 24; ++i) {
        p.top_k = i % 3 == 0 ? 0 : 40;
        p.xtc_probability = 1;
        p.xtc_threshold = 0.00001;
        p.temperature = 0.85;
        CHECK(ws.sample(logits, history, p, rng).token_id < n);
        p.temperature = 0;
        CHECK(ws.sample(logits, {}, p, rng).token_id < n);
        CHECK(ws.sample(logits, history, p, rng).token_id < n);
    }
    allocation_probe::active = false;
    std::cout << "hot path allocations = " << allocation_probe::calls << '\n';
    CHECK(allocation_probe::calls == 0);
}

void categorical() {
    SamplerWorkspace ws(5);
    Philox rng(983, 81);
    const std::array logits{0.f, 0.5f, 1.f, 1.5f, 2.f};
    std::array<int, 5> counts{};
    double denom = 0.0;
    for (double x : logits) {
        denom += std::exp(x);
    }
    CHECK(ws.reset(logits));
    constexpr int trials = 200000;
    for (int i = 0; i < trials; ++i) {
        const auto s = ws.draw(rng);
        CHECK(s.token_id < counts.size());
        ++counts[s.token_id];
        close(s.probability, std::exp(static_cast<double>(logits[s.token_id])) / denom);
        close(s.logprob, std::log(s.probability));
    }
    double chi2 = 0;
    for (std::size_t i = 0; i < counts.size(); ++i) {
        const double expected = trials * std::exp(static_cast<double>(logits[i])) / denom;
        const double delta = counts[i] - expected;
        chi2 += delta * delta / expected;
    }
    std::cout << "chi-square = " << chi2 << " (4 df, " << trials << " samples)\n";
    CHECK(chi2 < 18.467); // upper 0.1% critical value for four degrees of freedom
}
} // namespace

int main(int argc, char** argv) {
    struct Test {
        std::string_view name;
        void (*run)();
    };
    constexpr Test tests[] = {
        {"philox", philox}, {"greedy", greedy}, {"temperature", temperature},
        {"penalties", penalties}, {"dry", dry}, {"top_k", top_k}, {"top_p", top_p},
        {"min_p", min_p}, {"typical_p", typical_p}, {"xtc", xtc}, {"masks", masks},
        {"pipeline", pipeline}, {"allocation", allocation}, {"categorical", categorical}
    };
    for (auto test : tests) {
        if (argc == 2 && test.name == argv[1]) {
            test.run();
            return EXIT_SUCCESS;
        }
    }
    return EXIT_FAILURE;
}
