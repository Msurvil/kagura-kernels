// SPDX-License-Identifier: MIT
#include <kv_sink_evictor/evictor.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

std::size_t allocation_count() noexcept;

namespace {
using namespace kv_sink_evictor;

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "Failed at line %d: %s\n", __LINE__, #__VA_ARGS__); \
    std::exit(1); \
} } while (false)

struct Buffers {
    explicit Buffers(std::size_t budget) : evicted(2 * budget), kept(budget) {}
    std::vector<std::size_t> evicted;
    std::vector<Position> kept;

    Plan step(Evictor& e, std::span<const float> weights, std::size_t target,
              CompactionHooks hooks = {}) {
        CHECK(e.ingest_attention_scores(weights) == Status::ok);
        const auto plan = e.plan_eviction(target, evicted, kept, hooks);
        CHECK(plan.status == Status::ok);
        CHECK(plan.evicted_count + plan.kept_count == weights.size());
        CHECK(plan.kept_count == e.kept_count() && plan.kept_count <= target);
        CHECK(std::ranges::equal(e.positions(), std::span(kept).first(plan.kept_count)));
        CHECK(e.verify_invariants());
        return plan;
    }
};

void protection() {
    Evictor e({3, 2, 3});
    Buffers b(e.budget());
    std::array<float, 9> weights{};
    // During warm-up the protected regions overlap.
    b.step(e, std::span(weights).first(4), 4);
    weights[3] = 1;
    weights[4] = 1;
    b.step(e, std::span(weights).first(8), 6);
    CHECK(std::ranges::equal(e.positions(), std::array{0u, 1u, 2u, 5u, 6u, 7u}));
    CHECK(b.evicted[0] == 3 && b.evicted[1] == 4);
    b.step(e, weights, 100);
    CHECK(std::ranges::equal(e.positions(), std::array{0u, 1u, 2u, 5u, 6u, 8u, 9u, 10u}));

    for (const Config c : {Config{0, 0, 4}, Config{2, 0, 2}, Config{4, 0, 0}}) {
        Evictor fixed(c);
        b.step(fixed, std::span(weights).first(4), 4);
        b.step(fixed, std::span(weights).first(8), 4);
        for (std::size_t i = 0; i < 4; ++i) {
            CHECK(b.kept[i] == (i < c.sink_tokens ? i : i + 4));
        }
    }
}

void zipf() {
    Evictor e({2, 6, 24});
    Buffers b(e.budget());
    std::array<float, 64> w{};
    b.step(e, std::span(w).first(32), 32);
    // Permute the 38 historical slots to separate Zipf rank from recency.
    for (std::size_t rank = 0; rank < 38; ++rank) {
        w[2 + (11 * rank + 5) % 38] = 1.0F / static_cast<float>(rank + 1);
    }
    b.step(e, w, 32);
    CHECK(std::ranges::equal(e.positions().first(8), std::array{0u, 1u, 2u, 7u, 13u, 18u, 24u, 29u}));
    for (std::size_t i = 8; i < 32; ++i) {
        CHECK(b.kept[i] == i + 32);
    }
}

void decay() {
    for (double factor : {0.875, 1.0}) {
        Evictor e({1, 2, 29, factor});
        Buffers b(e.budget());
        std::array<float, 33> w{};
        for (Position t = 0; t < 10 * e.budget(); ++t) {
            for (std::size_t i = 0; i <= e.kept_count(); ++i) {
                const auto pos = i == e.kept_count() ? t : e.positions()[i];
                if (t < 160) {
                    w[i] = pos == 2 ? 1.0F : pos == 4 ? 0.75F : 0.0F;
                } else {
                    w[i] = pos == 162 ? 0.5F : pos == 164 ? 0.375F : 0.0F;
                }
            }
            b.step(e, std::span(w).first(e.kept_count() + 1), e.budget());
            if (t == 159) {
                CHECK(b.kept[1] == 2 && b.kept[2] == 4);
            }
        }
        const auto shift = factor == 1.0 ? 0u : 160u;
        CHECK(b.kept[1] == 2 + shift && b.kept[2] == 4 + shift);
    }
}

void pages() {
    for (std::size_t p : {16u, 32u}) {
        for (const auto mode : {Mode::page_max, Mode::page_mean}) {
            Evictor e({p, p, p, 0.5, mode, p});
            Buffers b(e.budget());
            std::vector<float> w(4 * p);
            w[p] = 1.0F;
            b.step(e, std::span(w).first(3 * p), e.budget());
            w[p] = 0;
            std::fill_n(w.data() + 2 * p, p, 0.25F);
            const auto plan = b.step(e, w, e.budget());
            CHECK(plan.evicted_count == p);
            const auto victim = mode == Mode::page_max ? 2 * p : p;
            for (std::size_t j = 0; j < p; ++j) {
                CHECK(b.evicted[j] == victim + j);
                CHECK(b.kept[p + j] == 3 * p - victim + j);
            }
            CHECK(e.scores()[p] == (mode == Mode::page_max ? 0.5 : 0.25));
        }
        // A non-aligned sink pins its entire page. The open tail also stays.
        Evictor e({3, 4 * p - 8, 5, 1, Mode::page_max, p});
        Buffers b(e.budget());
        std::vector<float> w(4 * p + 1);
        b.step(e, std::span(w).first(4 * p), e.budget());
        const auto plan = b.step(e, w, e.budget());
        CHECK(plan.evicted_count == p && b.evicted[0] == p);
        CHECK(b.kept[p - 1] == p - 1 && b.kept[p] == 2 * p);
        CHECK(e.positions().back() == 4 * p);
    }
}

void ties() {
    Evictor e({1, 3, 2});
    Buffers b(e.budget());
    std::array<float, 12> w{};
    b.step(e, std::span(w).first(6), 6);
    b.step(e, w, 6);
    CHECK(std::ranges::equal(e.positions(), std::array{0u, 7u, 8u, 9u, 10u, 11u}));
    b.step(e, std::span(w).first(7), 6);
    CHECK(b.evicted[0] == 1);
    CHECK(std::ranges::equal(e.positions(), std::array{0u, 8u, 9u, 10u, 11u, 12u}));
    Evictor empty({0, 3, 0});
    b.step(empty, std::span(w).first(3), 0);
    CHECK(empty.kept_count() == 0 && empty.next_position() == 3);
    b.step(empty, std::span(w).first(1), 1);
    CHECK(empty.positions()[0] == 3);
}

// Emulate a packed physical KV buffer with each row tagged by its original position.
struct Cache {
    std::vector<Position> slots;
    std::size_t page_size;
    std::size_t moves = 0;
    std::size_t trims = 0;

    static void move(void* ctx, std::size_t src, std::size_t dst, std::size_t length) noexcept {
        auto& cache = *static_cast<Cache*>(ctx);
        CHECK(src > dst && length > 0 && src + length <= cache.slots.size());
        CHECK(src % cache.page_size == 0 && dst % cache.page_size == 0);
        CHECK(length % cache.page_size == 0 || src + length == cache.slots.size());
        std::memmove(cache.slots.data() + dst, cache.slots.data() + src, length * sizeof(Position));
        ++cache.moves;
    }
    static void truncate(void* ctx, std::size_t old_size, std::size_t new_size) noexcept {
        auto& cache = *static_cast<Cache*>(ctx);
        CHECK(cache.slots.size() == old_size && new_size < old_size);
        cache.slots.resize(new_size);
        ++cache.trims;
    }
    CompactionHooks hooks() noexcept { return {this, move, truncate}; }
};

void compaction() {
    for (std::size_t p : {1u, 16u, 32u}) {
        Evictor e({p, 3 * p, p, 1, p == 1 ? Mode::token : Mode::page_mean, p});
        Buffers b(e.budget());
        Cache cache{{}, p};
        std::vector<float> w(7 * p);
        cache.slots.resize(5 * p);
        std::iota(cache.slots.begin(), cache.slots.end(), Position{0});
        b.step(e, std::span(w).first(5 * p), e.budget(), cache.hooks());
        CHECK(cache.moves == 0 && cache.trims == 0);
        cache.slots.resize(7 * p);
        std::iota(cache.slots.data() + 5 * p, cache.slots.data() + 7 * p, 5 * p);
        w[2 * p] = w[4 * p] = w[5 * p] = 1;
        b.step(e, w, e.budget(), cache.hooks());
        CHECK(cache.moves == 2 && cache.trims == 1);
        CHECK(std::ranges::equal(cache.slots, e.positions()));
        CHECK(b.evicted[0] == p && b.evicted[p] == 3 * p);
        cache.slots.push_back(7 * p);
        b.step(e, std::span(w).first(5 * p + 1), e.budget(), cache.hooks());
        CHECK(std::ranges::equal(cache.slots, e.positions()));
        CHECK(cache.trims == 2);
    }
}

void errors() {
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    for (const auto& c : {Config{0, 0, 0}, Config{1, 1, 1, -0.5}, Config{1, 1, 1, nan},
                          Config{1, 1, 1, 1.1}, Config{0, 64, 0, 1, Mode::page_max, 8},
                          Config{0, 64, 0, 1, Mode::token, 16},
                          Config{1, std::numeric_limits<std::size_t>::max(), 1}}) {
        bool rejected = false;
        try {
            Evictor bad(c);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        CHECK(rejected);
    }

    Evictor e({1, 1, 1, 0.5});
    Buffers b(e.budget());
    std::array<float, 4> w{0.25F, 0.5F, 0, 0};
    CHECK(e.plan_eviction(3, {}, {}).status == Status::no_pending_update);
    CHECK(e.ingest_attention_scores(w) == Status::invalid_size);
    b.step(e, std::span(w).first(3), 3);
    CHECK(e.ingest_attention_scores({}) == Status::invalid_size);
    for (float bad : {-1.0F, std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::quiet_NaN()}) {
        w[3] = bad;
        CHECK(e.ingest_attention_scores(w) == Status::invalid_weight);
    }
    w[3] = 1.0F;
    CHECK(e.ingest_attention_scores(w) == Status::ok);
    CHECK(e.ingest_attention_scores(w) == Status::plan_pending);
    Cache cache{{0, 1, 2, 3}, 1};
    b.evicted[0] = 99;
    CHECK(e.plan_eviction(1, b.evicted, b.kept, cache.hooks()).status == Status::target_too_small);
    CHECK(e.plan_eviction(3, {}, b.kept, cache.hooks()).status == Status::output_too_small);
    CHECK(e.plan_eviction(3, b.evicted, {}, cache.hooks()).status == Status::output_too_small);
    CHECK(b.evicted[0] == 99 && cache.moves == 0 && cache.trims == 0);
    CHECK(e.kept_count() == 3 && e.next_position() == 3 && e.scores()[1] == 0.5);
    CHECK(e.verify_invariants());
    CHECK(e.plan_eviction(3, b.evicted, b.kept, cache.hooks()).status == Status::ok);
    CHECK(e.scores()[1] == 0.75 && b.evicted[0] == 2 && e.next_position() == 4);
    CHECK(e.ingest_attention_scores(w) == Status::ok);
    e.cancel_update();
    b.step(e, std::span(w).first(3), 3);
    CHECK(e.scores()[1] == 0.875 && e.next_position() == 4);
    e.reset();
    CHECK(e.kept_count() == 0 && e.next_position() == 0 && e.verify_invariants());
    b.step(e, {}, 0);

    // Page rounding can make a nominally sufficient target impossible.
    Evictor pages_only({16, 0, 16, 1, Mode::page_max, 16});
    Buffers page_buffers(32);
    std::array<float, 48> page_weights{};
    page_buffers.step(pages_only, std::span(page_weights).first(32), 32);
    CHECK(pages_only.ingest_attention_scores(std::span(page_weights).first(33)) == Status::ok);
    CHECK(pages_only.plan_eviction(32, {}, {}).status == Status::target_too_small);
    pages_only.cancel_update();
    page_buffers.step(pages_only, page_weights, 32);
}

// Independent full sort of eligible units based on absolute positions.
void reference() {
    struct Token { Position pos; double score; };
    std::minstd_rand rng(9821);
    for (const Config c : {Config{1, 7, 2, 0.75}, Config{0, 9, 0, 0.0},
                           Config{4, 76, 16, 0.5, Mode::page_mean, 16},
                           Config{0, 160, 0, 1, Mode::page_max, 32},
                           Config{33, 170, 21, 0.75, Mode::page_mean, 32}}) {
        Evictor e(c);
        Buffers b(e.budget());
        const auto p = c.page_size;
        std::vector<Token> tokens;
        Position next = 0;
        for (int round = 0; round < 400; ++round) {
            const auto incoming = rng() % (e.budget() + 1);
            for (std::size_t i = 0; i < incoming; ++i) {
                tokens.push_back({next++, 0.0});
            }
            std::vector<float> weights;
            for (auto& token : tokens) {
                const float mass = static_cast<float>(rng() % 8) / 8;
                weights.push_back(mass);
                token.score = c.decay * token.score + mass;
            }
            std::vector<std::pair<double, std::size_t>> ranks;
            for (std::size_t i = 0; i + p <= tokens.size(); i += p) {
                if (tokens[i].pos < c.sink_tokens ||
                    next - tokens[i + p - 1].pos <= c.recent_window) {
                    continue;
                }
                double score = 0;
                for (std::size_t j = i; j < i + p; ++j) {
                    if (c.mode == Mode::page_max) {
                        score = std::max(score, tokens[j].score);
                    } else {
                        score += tokens[j].score / static_cast<double>(p);
                    }
                }
                ranks.emplace_back(score, i);
            }
            std::sort(ranks.begin(), ranks.end());
            const auto pinned = tokens.size() - p * ranks.size();
            const auto target = std::max<std::size_t>(pinned, rng() % (e.budget() + 1));
            CHECK(target <= e.budget());
            std::vector<bool> discard(tokens.size());
            auto count = tokens.size();
            for (const auto& rank : ranks) {
                if (count <= target) {
                    break;
                }
                for (std::size_t j = 0; j < p; ++j) {
                    discard[rank.second + j] = true;
                }
                count -= p;
            }
            const auto plan = b.step(e, weights, target);
            CHECK(plan.kept_count == count && e.next_position() == next);
            std::vector<Token> survivors;
            std::size_t dropped = 0;
            for (std::size_t i = 0; i < tokens.size(); ++i) {
                if (discard[i]) {
                    CHECK(b.evicted[dropped++] == i);
                } else {
                    CHECK(b.kept[survivors.size()] == tokens[i].pos);
                    CHECK(e.scores()[survivors.size()] == tokens[i].score);
                    survivors.push_back(tokens[i]);
                }
            }
            tokens.swap(survivors);
        }
    }
}

void allocations() {
    for (const auto c : {Config{1, 111, 16}, Config{16, 96, 16, 0.5, Mode::page_max, 16},
                         Config{32, 64, 32, 0.5, Mode::page_mean, 32}}) {
        Evictor e(c);
        Buffers b(e.budget());
        std::array<float, 256> w{};
        for (std::size_t i = 0; i < w.size(); ++i) {
            w[i] = static_cast<float>((i * 13) % 19);
        }
        const auto before = allocation_count();
        b.step(e, std::span(w).first(128), 128);
        b.step(e, w, 128);
        for (int i = 0; i < 256; ++i) {
            b.step(e, std::span(w).first(e.kept_count() + 1), 128);
        }
        e.reset();
        CHECK(allocation_count() == before);
    }
}

void streaming() {
    constexpr std::size_t budget = 512;
    constexpr Position steps = 20'000;
    Evictor e({4, 380, 128, 0.99});
    Buffers b(budget);
    Cache cache{{}, 1};
    cache.slots.reserve(budget + 1);
    std::array<float, budget + 1> w{};
    std::minstd_rand rng(42);
    const auto start = std::chrono::steady_clock::now();
    for (Position t = 0; t < steps; ++t) {
        cache.slots.push_back(t);
        const auto n = cache.slots.size();
        for (std::size_t i = 0; i < n; ++i) {
            w[i] = static_cast<float>(rng() % 1024) / 1024;
        }
        const auto plan = b.step(e, std::span(w).first(n), budget, cache.hooks());
        CHECK(plan.kept_count == std::min(budget, n));
        CHECK(cache.slots.size() == plan.kept_count && e.next_position() == t + 1);
        if (plan.evicted_count) {
            CHECK(b.evicted[0] >= 4 && b.evicted[0] < n - 128);
        }
        CHECK(std::ranges::equal(cache.slots, e.positions()));
    }
    CHECK(cache.trims == steps - budget);
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start);
    std::printf("20000 steps, budget 512, %zu evictions, %.6f s\n", cache.trims, elapsed.count());
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        return 2;
    }
    const std::string_view name(argv[1]);
    constexpr std::pair<std::string_view, void (*)()> tests[] = {
        {"protection", protection}, {"zipf", zipf}, {"decay", decay}, {"pages", pages},
        {"ties", ties}, {"compaction", compaction}, {"errors", errors},
        {"reference", reference}, {"allocations", allocations}, {"streaming", streaming}
    };
    for (const auto& test : tests) {
        if (test.first == name) {
            test.second();
            return 0;
        }
    }
    return 2;
}
