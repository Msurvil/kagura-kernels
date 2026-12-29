// SPDX-License-Identifier: MIT
#include "kv_vmm/cache.hpp"

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <exception>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <thread>

using namespace kv_vmm;

namespace {

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(\
    "line " + std::to_string(__LINE__) + " failed " #expr); } while (false)

template<class Error, class F>
void expect(F fn) {
    try {
        fn();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected exception was not raised");
}

constexpr std::size_t width = 5;
constexpr std::size_t page_bytes = 2 * width * page_size;

std::vector<Byte> pattern(Token token, std::size_t bytes = 2 * width) {
    std::vector<Byte> data(bytes);
    for (auto& byte : data) {
        token = 1664525u * token + 1013904223u;
        byte = static_cast<Byte>(token >> 24);
    }
    return data;
}

void append(Cache& cache, SlotId id, Token token) {
    cache.append(id, token, pattern(token));
}

void check_slot(Cache& cache, SlotId id, std::span<const Token> tokens) {
    CHECK(cache.size(id) == tokens.size());
    for (std::size_t i = 0; i < tokens.size(); ++i) CHECK(cache.read(id, i) == pattern(tokens[i]));
}

template<class T>
void check_empty(T& pool) {
    pool.compact();
    CHECK(pool.verify_invariants());
    const auto stats = pool.stats();
    CHECK(stats.references == 0 && stats.live_pages == 0);
    CHECK(stats.capacity_pages == 0 && stats.committed_bytes == 0);
}

void budget() {
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    expect<std::invalid_argument>([] { PagePool p({100, 0, 1}); });
    expect<std::invalid_argument>([] { PagePool p({100, 1, 0}); });
    expect<std::invalid_argument>([] { PagePool p({limit, limit, 2}); });
    expect<std::invalid_argument>([] { PagePool p({limit, 1, limit}); });
#ifndef KV_VMM_HAS_CUDA
    CHECK(!cuda_available());
    expect<std::invalid_argument>([] { PagePool p({0, width, 1, Backend::cuda}); });
#endif
    PagePool too_small({2 * page_bytes - 1, width, 2});
    expect<BudgetExceeded>([&] { (void)too_small.allocate(); });
    CHECK(too_small.stats().peak_committed_bytes == 0);

    PagePool pool({4 * page_bytes - 1, width, 2});
    auto a = pool.allocate();
    auto b = pool.allocate();
    expect<BudgetExceeded>([&] { (void)pool.clone(a); });
    CHECK(pool.stats().peak_committed_bytes == 2 * page_bytes);
    CHECK(pool.stats().live_pages == 2 && pool.verify_invariants());
    pool.release(b);
    pool.release(a);
    check_empty(pool);

    Cache cache({page_bytes, width, 1});
    cache.create(0);
    append(cache, 0, 42);
    cache.fork(0, 1);
    const auto page = cache.page(0, 0);
    expect<BudgetExceeded>([&] { append(cache, 1, 43); });
    expect<BudgetExceeded>([&] { cache.unshare(0, 0); });
    CHECK(cache.size(1) == 1 && cache.page(1, 0) == page && cache.refcount(page) == 2);
    CHECK(cache.read(1, 0) == pattern(42) && cache.verify_invariants());
    cache.evict(1);
    for (Token i = 1; i < page_size; ++i) append(cache, 0, i);
    expect<BudgetExceeded>([&] { append(cache, 0, 50); });
    CHECK(cache.size(0) == page_size && cache.stats().peak_committed_bytes == page_bytes);
    cache.evict(0);
    check_empty(cache);
}

void reuse() {
    PagePool pool({page_bytes * 16, width, 16});
    auto old = pool.allocate();
    pool.write(old, 0, pattern(123, page_bytes));
    pool.retain(old);
    expect<std::logic_error>([&] { pool.write(old, 0, pattern(1)); });
    pool.release(old);
    CHECK(pool.refcount(old) == 1);
    pool.release(old);
    expect<std::out_of_range>([&] { pool.release(old); });
    auto fresh = pool.allocate();
    CHECK(old.id == fresh.id && fresh != old);
    expect<std::out_of_range>([&] { pool.retain(old); });
    std::vector<Byte> bytes(page_bytes, 255);
    pool.read(fresh, 0, bytes);
    CHECK(bytes == std::vector<Byte>(page_bytes));
    expect<std::out_of_range>([&] { pool.read(fresh, 1, bytes); });
    expect<std::out_of_range>([&] { pool.write(fresh, std::size_t(-1), bytes); });
    pool.release(fresh);
    check_empty(pool);
    auto regrown = pool.allocate();
    expect<std::out_of_range>([&] { pool.release(fresh); });
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 200000; ++i) pool.release(pool.allocate());
    const auto us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start);
    std::cout << us.count() / 200000 << " us/alloc+free\n";
    CHECK(pool.stats().capacity_pages == 16 && pool.stats().references == 1);
    pool.release(regrown);
    check_empty(pool);
}

void prefix() {
    Cache cache({4 * page_bytes, width, 2});
    cache.create(0);
    std::vector<Token> prompt;
    for (Token i = 0; i < 3 * page_size; ++i) {
        prompt.push_back(i);
        append(cache, 0, i);
    }
    for (SlotId i = 1; i < 32; ++i) {
        if (i % 2) cache.fork(0, i);
        else CHECK(cache.share_prefix(i, prompt) == prompt.size());
        for (std::size_t j = 0; j < 3; ++j) CHECK(cache.page(i, j) == cache.page(0, j));
    }
    CHECK(cache.stats().live_pages == 3 && cache.stats().references == 96);
    CHECK(cache.refcount(cache.page(0, 0)) == 32);
    append(cache, 1, 777);
    CHECK(cache.refcount(cache.page(1, 2)) == 32);
    CHECK(cache.stats().live_pages == 4);
    cache.evict(0);
    CHECK(cache.verify_invariants());
    for (SlotId i = 2; i < 32; ++i) {
        check_slot(cache, i, prompt);
        cache.evict(i);
    }
    CHECK(cache.refcount(cache.page(1, 1)) == 1);
    cache.evict(1);
    check_empty(cache);
}

void divergence(Backend backend = Backend::host) {
    const auto slab = PagePool({0, width, 2, backend}).stats().slab_bytes;
    Cache cache({3 * slab, width, 2, backend});
    cache.create(1);
    std::vector<Token> seq;
    for (Token i = 0; i < 27; ++i) {
        seq.push_back(i);
        append(cache, 1, i);
    }
    cache.fork(1, 2);
    auto branch = seq;
    branch[19] = 999;
    CHECK(cache.share_prefix(3, branch) == 19);
    CHECK(cache.refcount(cache.page(1, 1)) == 3);
    CHECK(cache.stats().live_pages == 2);
    expect<std::out_of_range>([&] { (void)cache.read(3, 19); });
    append(cache, 3, 999);
    CHECK(cache.page(1, 1) != cache.page(3, 1) && cache.page(1, 0) == cache.page(3, 0));
    CHECK(cache.refcount(cache.page(1, 1)) == 2);
    append(cache, 2, 333);
    cache.unshare(2, 0);
    CHECK(cache.refcount(cache.page(1, 0)) == 2 && cache.refcount(cache.page(2, 0)) == 1);
    cache.unshare(2, 0);
    CHECK(cache.stats().live_pages == 5);
    check_slot(cache, 1, seq);
    seq.push_back(333);
    check_slot(cache, 2, seq);
    branch.resize(20);
    check_slot(cache, 3, branch);
    CHECK(cache.verify_invariants());
    for (auto i : {1u, 2u, 3u}) cache.evict(i);
    check_empty(cache);
}

void radix() {
    Cache cache({32 * page_bytes, width, 2});
    std::vector<std::vector<Token>> seqs{
        {1,2,3,4,5,6,7}, {1,2,3,4,8,9}, {1,2}, {1,2,3,4,8,10}, {1,2,3}, {7,8}, {}};
    const std::array<std::size_t, 7> matches{0,4,2,5,3,0,0};
    for (SlotId i = 0; i < seqs.size(); ++i) {
        auto matched = cache.share_prefix(i, seqs[i]);
        CHECK(matched == matches[i]);
        for (auto j = matched; j < seqs[i].size(); ++j) append(cache, i, seqs[i][j]);
        CHECK(cache.verify_invariants());
    }
    expect<std::invalid_argument>([&] { cache.create(0); });
    expect<std::invalid_argument>([&] { cache.fork(0, 0); });
    expect<std::invalid_argument>([&] { cache.append(1, 10, {}); });
    expect<std::out_of_range>([&] { cache.evict(42); });
    for (SlotId id : {0u, 1u, 4u, 5u, 2u, 6u}) {
        cache.evict(id);
        CHECK(cache.verify_invariants());
    }
    CHECK(cache.share_prefix(7, seqs[0]) == 4);
    cache.evict(3);
    CHECK(cache.share_prefix(8, seqs[1]) == 4);
    cache.evict(7);
    CHECK(cache.verify_invariants());
    cache.evict(8);
    CHECK(cache.share_prefix(9, seqs[3]) == 0);
    cache.evict(9);
    check_empty(cache);
}

void cycles(Backend backend = Backend::host) {
    constexpr std::size_t odd_width = 129;
    const auto slab = PagePool({0, odd_width, 4, backend}).stats().slab_bytes;
    PagePool pool({slab, odd_width, 4, backend});
    std::array<Page, 4> pages;
    for (auto& page : pages) page = pool.allocate();
    pool.release(pages[1]);
    pool.release(pages[2]);
    CHECK(pool.compact(Layout::by_id).copies == 1);
    pages[2] = pool.allocate();
    pages[1] = pool.allocate();
    for (Token i = 0; i < pages.size(); ++i) pool.write(pages[i], 0, pattern(i, pool.page_bytes()));
    // Frames now contain IDs [0,3,2,1]. No idle page is available.
    expect<BudgetExceeded>([&] { (void)pool.allocate(); });
    const auto result = pool.compact(Layout::by_id);
    CHECK(result.cycles == 1 && result.swaps == 1 && result.copies == 0);
    CHECK(pool.stats().peak_committed_bytes == slab && pool.verify_invariants());
    for (Token i = 0; i < pages.size(); ++i) {
        std::vector<Byte> bytes(pool.page_bytes());
        pool.read(pages[i], 0, bytes);
        CHECK(bytes == pattern(i, bytes.size()) && pool.frame(pages[i]) == i);
        pool.release(pages[i]);
    }
    check_empty(pool);
}

void regrow(Backend backend = Backend::host) {
    const auto slab = PagePool({0, width, 4, backend}).stats().slab_bytes;
    PagePool pool({3 * slab, width, 4, backend});
    std::array<Page, 12> pages;
    std::array<Token, 12> seeds{};
    auto fill = [&](Token i, Token seed) {
        pages[i] = pool.allocate();
        seeds[i] = seed;
        pool.write(pages[i], 0, pattern(seed, page_bytes));
    };
    for (Token i = 0; i < pages.size(); ++i) fill(i, i);
    pool.retain(pages[11]);
    for (Token round = 0; round < 8; ++round) {
        for (Token i = 0; i < 4; ++i) pool.release(pages[i]);
        const auto result = pool.compact();
        CHECK(result.released_bytes == slab && pool.stats().committed_bytes == 2 * slab);
        if (!round) CHECK(result.copies == 4);
        for (Token i = 0; i < 4; ++i) fill(i, 100 * (round + 1) + i);
        CHECK(pool.stats().committed_bytes == 3 * slab);
        const auto sorted = pool.compact(Layout::by_id);
        if (!round) CHECK(sorted.cycles > 0 && sorted.swaps > sorted.cycles);
        CHECK(pool.refcount(pages[11]) == 2 && pool.verify_invariants());
        for (Token i = 0; i < pages.size(); ++i) {
            std::vector<Byte> bytes(page_bytes);
            pool.read(pages[i], 0, bytes);
            CHECK(bytes == pattern(seeds[i], page_bytes));
        }
    }
    CHECK(pool.stats().peak_committed_bytes == 3 * slab);
    pool.release(pages[11]);
    for (auto p : pages) pool.release(p);
    check_empty(pool);
}

// Evict alternating frames around an aliased tail. A truncated match
// and an exact fork both have to follow the relocation, then diverge.
std::vector<Byte> shared_tail(Backend backend = Backend::host) {
    const auto slab = PagePool({0, width, 2, backend}).stats().slab_bytes;
    Cache cache({3 * slab - 1, width, 2, backend});
    cache.create(0);
    cache.create(1);
    std::vector<Token> prompt;
    for (Token i = 0; i < 29; ++i) {
        append(cache, 0, i + 100);
        append(cache, 1, i);
        prompt.push_back(i);
    }
    cache.fork(1, 2);
    auto short_prompt = prompt;
    short_prompt.resize(21);
    CHECK(cache.share_prefix(3, short_prompt) == 21);
    const auto tail = cache.page(1, 1);
    CHECK(cache.refcount(tail) == 3);
    expect<BudgetExceeded>([&] { append(cache, 3, 200); });
    cache.evict(0);
    const auto shrink = cache.compact();
    CHECK(shrink.copies == 1 && shrink.released_bytes == slab);
    CHECK(cache.refcount(tail) == 3 && cache.page(3, 1) == tail);
    CHECK(cache.stats().committed_bytes == slab && cache.verify_invariants());
    append(cache, 3, 200);
    short_prompt.push_back(200);
    append(cache, 2, 201);
    auto forked = prompt;
    forked.push_back(201);
    cache.compact(Layout::by_id);
    CHECK(cache.refcount(tail) == 1 && cache.refcount(cache.page(1, 0)) == 3);
    CHECK(cache.stats().peak_committed_bytes == 2 * slab && cache.verify_invariants());
    check_slot(cache, 1, prompt);
    check_slot(cache, 2, forked);
    check_slot(cache, 3, short_prompt);
    std::vector<Byte> snapshot;
    for (SlotId id = 1; id <= 3; ++id) {
        for (std::size_t i = 0; i < cache.size(id); ++i) {
            const auto bytes = cache.read(id, i);
            snapshot.insert(snapshot.end(), bytes.begin(), bytes.end());
        }
        cache.evict(id);
    }
    check_empty(cache);
    return snapshot;
}

void context() {
    Cache cache({max_context * 2 * width, width, 64});
    cache.create(0);
    std::vector<Token> tokens(max_context);
    for (Token i = 0; i < max_context; ++i) {
        tokens[i] = i;
        append(cache, 0, i);
    }
    CHECK(cache.stats().live_pages == 8192);
    CHECK(cache.share_prefix(1, tokens) == max_context);
    expect<std::length_error>([&] { append(cache, 0, 0); });
    tokens.push_back(1);
    expect<std::length_error>([&] { cache.share_prefix(2, tokens); });
    tokens.pop_back();
    cache.evict(0);
    CHECK(cache.verify_invariants());
    check_slot(cache, 1, tokens);
    cache.evict(1);
    check_empty(cache);
}

void chaos() {
    constexpr SlotId count = 96;
    constexpr auto ceiling = 48 * page_bytes;
    Cache cache({ceiling, width, 4});
    using Sequence = std::vector<Token>;
    std::array<Sequence, count> model;
    std::array<bool, count> active{};
    cache.create(0);
    active[0] = true;
    for (Token i = 0; i < 19; ++i) {
        append(cache, 0, i);
        model[0].push_back(i);
    }
    for (SlotId id = 1; id < count; ++id) {
        cache.fork(0, id);
        model[id] = model[0];
        active[id] = true;
    }

    auto validate = [&] {
        CHECK(cache.verify_invariants());
        CHECK(cache.stats().peak_committed_bytes <= ceiling);
        std::size_t refs = 0;
        for (SlotId i = 0; i < count; ++i) {
            if (!active[i]) continue;
            check_slot(cache, i, model[i]);
            refs += (model[i].size() + page_size - 1) / page_size;
        }
        CHECK(cache.stats().references == refs);
    };

    std::mt19937 random(0xF8016u);
    unsigned denied = 0, forks = 0, evictions = 0, appends = 0, compactions = 0;
    for (int op = 0; op < 100000; ++op) {
        const auto slot = static_cast<SlotId>(1 + random() % (count - 1));
        const auto action = random() % 100;
        auto& seq = model[slot];
        try {
            if (action < 8) {
                cache.compact(action % 2 ? Layout::by_id : Layout::tail_only);
                ++compactions;
            } else if (!active[slot]) {
                auto source = static_cast<SlotId>(random() % count);
                if (!active[source]) source = 0;
                if (action < 53) {
                    cache.fork(source, slot);
                    seq = model[source];
                    ++forks;
                } else {
                    auto query = model[source];
                    query.resize(random() % (query.size() + 1));
                    query.push_back(static_cast<Token>(random() % 24));
                    std::size_t best = 0;
                    for (SlotId i = 0; i < count; ++i) {
                        if (!active[i]) continue;
                        std::size_t n = 0;
                        while (n < std::min(query.size(), model[i].size()) && query[n] == model[i][n]) ++n;
                        best = std::max(best, n);
                    }
                    CHECK(cache.share_prefix(slot, query) == best);
                    seq.assign(query.begin(), query.begin() + best);
                }
                active[slot] = true;
            } else if (action < 31) {
                cache.evict(slot);
                active[slot] = false;
                ++evictions;
            } else if (action < 40 && !seq.empty()) {
                cache.unshare(slot, (random() % seq.size()) / page_size);
            } else {
                const auto token = static_cast<Token>(random() % 64);
                append(cache, slot, token);
                seq.push_back(token);
                ++appends;
            }
        } catch (const BudgetExceeded&) {
            ++denied;
            CHECK(cache.stats().committed_bytes == ceiling);
            CHECK(cache.size(slot) == seq.size());
        }
        if (op % 251 == 0) validate();
    }
    validate();
    CHECK(denied && forks && evictions && appends && compactions);
    for (SlotId id = 0; id < count; ++id) {
        if (active[id]) cache.evict(id);
    }
    check_empty(cache);
    std::cout << "100000 operations, " << appends << " appends, " << forks << " forks, "
              << evictions << " evictions, " << compactions << " compactions, " << denied
              << " budget denials, 0 leaked pages, 0 dangling refs\n";
}

void contention() {
    constexpr SlotId threads = 8;
    Cache cache({32 * page_bytes, width, 4});
    cache.create(0);
    for (Token i = 0; i < 19; ++i) append(cache, 0, i);
    std::array<std::exception_ptr, threads> errors{};
    std::barrier start(threads);
    std::vector<std::jthread> workers;
    for (SlotId i = 0; i < threads; ++i) {
        workers.emplace_back([&, i] {
            start.arrive_and_wait();
            try {
                const auto slot = i + 1;
                for (Token j = 0; j < 1600; ++j) {
                    cache.fork(0, slot);
                    append(cache, slot, j + i);
                    cache.unshare(slot, 0);
                    CHECK(cache.read(slot, 19) == pattern(j + i));
                    CHECK(cache.read(slot, 18) == pattern(18));
                    cache.compact(j % 2 ? Layout::tail_only : Layout::by_id);
                    if (j % 71 == 0) CHECK(cache.verify_invariants());
                    cache.evict(slot);
                    CHECK(cache.size(0) == 19);
                }
            } catch (...) {
                errors[i] = std::current_exception();
            }
        });
    }
    workers.clear(); // Join before reading errors or final counters.
    for (auto error : errors) if (error) std::rethrow_exception(error);
    CHECK(cache.verify_invariants() && cache.stats().references == 2);
    cache.evict(0);
    check_empty(cache);
    std::cout << "102400 concurrent calls, 0 leaked pages, 0 dangling refs\n";
}

void parity() {
    CHECK(shared_tail(Backend::host) == shared_tail(Backend::cuda));
    for (const auto backend : {Backend::host, Backend::cuda}) {
        divergence(backend);
        cycles(backend);
        regrow(backend);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view name = argc == 2 ? argv[1] : "";
        if (name == "budget") budget();
        else if (name == "reuse") reuse();
        else if (name == "prefix") prefix();
        else if (name == "divergence") divergence();
        else if (name == "radix") radix();
        else if (name == "cycles") cycles();
        else if (name == "regrow") regrow();
        else if (name == "shared_tail") shared_tail();
        else if (name == "context") context();
        else if (name == "chaos") chaos();
        else if (name == "contention") contention();
        else if (name == "cuda_parity") {
            if (!cuda_available()) return 77;
            parity();
        } else throw std::invalid_argument("unknown test");
        std::cout << name << " passed\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
