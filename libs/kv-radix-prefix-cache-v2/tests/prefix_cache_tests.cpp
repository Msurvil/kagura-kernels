// SPDX-License-Identifier: MIT
#include "kv_radix/prefix_cache.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>

namespace {
using namespace kv_radix;
using enum InsertResult;
using enum ReleaseReason;

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::cerr << "Check failed on line " << __LINE__ << ": " #__VA_ARGS__ << '\n'; \
    std::abort(); } } while (false)

constexpr NamespaceId a{1, 0}, b{2, 0}, c{3, 0}, adapter{1, 1};
using Tokens = std::initializer_list<Token>;
using Ids = std::initializer_list<PageId>;

InsertResult put(PrefixCache& cache, NamespaceId ns, Tokens key, Ids ids,
                 EntryOptions options = {}) {
    return cache.insert(ns, key, ids, options);
}

Lease get(const PrefixCache& cache, NamespaceId ns, Tokens key) {
    return cache.lookup(ns, key);
}

void expect(const PrefixCache& cache, NamespaceId ns, Tokens key, Ids ids) {
    auto lease = get(cache, ns, key);
    CHECK(std::ranges::equal(lease.pages(), ids));
    CHECK(static_cast<bool>(lease) == (ids.size() != 0));
}

struct Log {
    std::vector<Release> events;
    ReleaseCallback callback() {
        return [this](Release event) { events.push_back(event); };
    }
    void take(std::initializer_list<Release> expected) {
        CHECK(std::ranges::equal(events, expected));
        events.clear();
    }
};

void isolation() {
    Log log;
    // Force all namespaces and branches into the same stripe.
    PrefixCache cache({10, 2, 1}, log.callback());
    CHECK(put(cache, a, {1, 2, 3, 4}, {0, 1}) == inserted);
    expect(cache, b, {1, 2, 3, 4}, {});
    expect(cache, adapter, {1, 2, 3, 4}, {});
    CHECK(put(cache, b, {1, 2, 3, 4}, {2, 3}) == inserted);
    CHECK(put(cache, adapter, {1, 2, 3, 4}, {4, 5}) == inserted);
    CHECK(put(cache, a, {1, 2, 3, 5}, {0, 6}) == inserted);
    CHECK(put(cache, a, {7, 8, 3, 4}, {7, 8}) == inserted);
    expect(cache, a, {1, 2, 3, 4}, {0, 1});
    expect(cache, b, {1, 2, 3, 4}, {2, 3});
    expect(cache, adapter, {1, 2, 3, 4}, {4, 5});
    expect(cache, a, {1, 2, 3, 5}, {0, 6});
    expect(cache, a, {7, 8, 3, 4, 9}, {7, 8});
    expect(cache, a, {1, 3, 3, 4}, {});
    expect(cache, a, {1}, {});
    expect(cache, a, {1, 2, 3}, {0});
    CHECK(get(cache, a, {1, 2, 9, 9}).matched_tokens() == 2);
    CHECK(cache.tenant_pages(1) == 7);
    CHECK(cache.tenant_pages(2) == 2);
    CHECK(cache.verify_invariants());
}

void ttl() {
    Log log;
    PrefixCache cache({8, 1, 3, {{1, {3, 6}}}}, log.callback());
    CHECK(put(cache, a, {7, 1}, {50, 10}, {5}) == inserted);
    CHECK(put(cache, a, {7, 2}, {50, 20}, {9}) == inserted);
    CHECK(put(cache, b, {7}, {30}) == inserted);
    CHECK(cache.expire_before(4) == 0);
    expect(cache, a, {7, 1}, {50, 10});
    CHECK(cache.expire_before(5) == 1);
    log.take({{a, 10, expiration}});
    expect(cache, a, {7, 1}, {50});
    expect(cache, a, {7, 2}, {50, 20});
    CHECK(cache.expire_before(1) == 0);
    CHECK(cache.stats().now_tick == 5);
    CHECK(put(cache, a, {8}, {40}, {5}) == expired);
    CHECK(put(cache, a, {7, 2}, {50, 20}, {11}) == refreshed);
    CHECK(put(cache, a, {7}, {50}, {6}) == refreshed);
    CHECK(cache.expire_before(10) == 0);
    CHECK(cache.expire_before(11) == 2);
    log.take({{a, 20, expiration}, {a, 50, expiration}});
    CHECK(cache.expire_before(11) == 0);
    CHECK(cache.tenant_pages(1) == 0);
    CHECK(cache.expire_before(std::numeric_limits<Tick>::max()) == 0);
    expect(cache, b, {7}, {30});
    CHECK(cache.verify_invariants());
}

void refresh() {
    Log log;
    PrefixCache cache({8, 1, 8}, log.callback());
    for (Token k = 0; k < 8; ++k) CHECK(put(cache, a, {k}, {k}, {1}) == inserted);
    std::barrier start(4);
    std::vector<std::thread> workers;
    for (Token w = 0; w < 4; ++w) {
        workers.emplace_back([&, w] {
            start.arrive_and_wait();
            for (Token i = 0; i < 1024; ++i) {
                const Token k = (i + w) % 8;
                CHECK(put(cache, a, {k}, {k}, {Tick{10} + w}) == refreshed);
                if (i % 128 == 0) CHECK(cache.verify_invariants());
            }
        });
    }
    for (auto& worker : workers) worker.join();
    CHECK(cache.expire_before(12) == 0);
    CHECK(cache.expire_before(13) == 8);
    CHECK(cache.verify_invariants());
}

void quotas() {
    Log log;
    {
        PrefixCache cache({5, 1, 4, {{1, {2, 2}}, {2, {1, 3}}}}, log.callback());
        CHECK(put(cache, a, {1}, {1}) == inserted);
        CHECK(put(cache, adapter, {1}, {2}) == inserted);
        CHECK(put(cache, b, {1, 2, 3}, {3, 4, 5}) == inserted);
        CHECK(put(cache, c, {1}, {6}) == inserted);
        log.take({{b, 5, eviction}});
        CHECK(cache.tenant_pages(1) == 2);
        CHECK(cache.tenant_pages(2) == 2);
        // Replace at an equal ceiling and floor, across adapters.
        CHECK(put(cache, adapter, {2}, {7}) == inserted);
        log.take({{a, 1, eviction}});
        CHECK(cache.tenant_pages(1) == 2);
        CHECK(put(cache, a, {1, 2, 3}, {8, 9, 10}) == no_space);
        CHECK(cache.evict(10) == 2);
        log.take({{b, 4, eviction}, {c, 6, eviction}});
        CHECK(cache.evict() == 0);
        CHECK(put(cache, c, {4, 5, 6}, {8, 9, 10}) == no_space);
        CHECK(cache.tenant_pages(3) == 0);
        CHECK(cache.verify_invariants());
    }
    log.events.clear();
    {
        PrefixCache cache({4, 1, 2, {{1, {1, 2}}}}, log.callback());
        CHECK(put(cache, b, {1}, {1}) == inserted);
        CHECK(put(cache, a, {1, 2}, {2, 3}) == inserted);
        // A ceiling binds even with global headroom and an older tenant.
        auto held = get(cache, a, {1, 2});
        CHECK(put(cache, adapter, {8}, {4}) == no_space);
        held.reset();
        CHECK(put(cache, adapter, {8}, {4}) == inserted);
        log.take({{a, 3, eviction}});
        CHECK(put(cache, a, {1, 9}, {2, 5}) == inserted);
        log.take({{adapter, 4, eviction}});
        CHECK(cache.verify_invariants());
    }
    log.events.clear();
    {
        // A two-page admission needs both a local and a global victim.
        PrefixCache cache({4, 1, 4, {{1, {1, 3}}}}, log.callback());
        CHECK(put(cache, b, {1, 2}, {1, 2}) == inserted);
        CHECK(put(cache, a, {1, 2}, {3, 4}) == inserted);
        CHECK(put(cache, adapter, {4, 5}, {5, 6}) == inserted);
        log.take({{a, 4, eviction}, {b, 2, eviction}});
        CHECK(cache.tenant_pages(1) == 3 && cache.tenant_pages(2) == 1);
        CHECK(cache.verify_invariants());
    }
    log.events.clear();
    {
        PrefixCache cache({3}, log.callback());
        CHECK(put(cache, a, {1, 2}, {1, 2}) == inserted);
        CHECK(put(cache, b, {1}, {3}) == inserted);
        auto held = get(cache, a, {1, 2});
        CHECK(put(cache, c, {1, 2}, {4, 5}) == no_space);
        log.take({}); // Planning one available victim must have no side effects.
        expect(cache, b, {1}, {3});
        CHECK(cache.verify_invariants());
    }
}

void priority() {
    Log log;
    PrefixCache cache({3, 1, 8, {{1, {0, 3, 2}}}}, log.callback());
    CHECK(put(cache, a, {1}, {1}, {{}, 2}) == inserted);
    CHECK(put(cache, b, {1}, {2}) == inserted);
    CHECK(put(cache, c, {1}, {3}) == inserted);
    // (age 2 / weight 4) loses to (age 1 / weight 1).
    CHECK(put(cache, b, {2}, {4}) == inserted);
    log.take({{b, 2, eviction}});
    expect(cache, c, {1}, {3});
    CHECK(cache.evict() == 1); // Equal weighted age, older wins.
    log.take({{a, 1, eviction}});
    CHECK(cache.evict(2) == 2);
    log.take({{b, 4, eviction}, {c, 3, eviction}});
    CHECK(put(cache, a, {2, 3, 4}, {7, 9, 8}) == inserted);
    CHECK(cache.evict(3) == 3);
    log.take({{a, 8, eviction}, {a, 9, eviction}, {a, 7, eviction}});
    CHECK(cache.verify_invariants());
}

void leases() {
    Log log;
    PrefixCache cache({3}, log.callback());
    CHECK(put(cache, a, {1, 2}, {1, 2}, {4}) == inserted);
    auto first = get(cache, a, {1, 2});
    auto second = get(cache, a, {1});
    Lease moved(std::move(first));
    CHECK(!first && first.matched_tokens() == 0 && first.pages().empty());
    CHECK(cache.evict(3) == 0);
    CHECK(cache.expire_before(4) == 2);
    CHECK(cache.stats().retired_pages == 2 && cache.stats().live_pages == 0);
    CHECK(cache.tenant_pages(1) == 2);
    expect(cache, a, {1, 2}, {});
    CHECK(put(cache, b, {1}, {1}) == conflict);
    CHECK(put(cache, a, {1, 2}, {3, 4}) == no_space);
    CHECK(put(cache, a, {1}, {3}) == inserted);
    expect(cache, a, {1}, {3});
    CHECK(std::ranges::equal(moved.pages(), std::array<PageId, 2>{1, 2}));
    CHECK(cache.verify_invariants());
    log.take({});
    moved.reset();
    log.take({{a, 2, expiration}});
    CHECK(cache.stats().retired_pages == 1);
    second = get(cache, a, {1});
    log.take({{a, 1, expiration}});
    CHECK(cache.evict() == 0);
    second.reset();
    CHECK(cache.evict() == 1);
    log.take({{a, 3, eviction}});
    CHECK(cache.verify_invariants());
}

void ownership() {
    Log log;
    Lease survivor;
    {
        PrefixCache cache({4}, [&](Release event) {
            // Reentrant metadata reads would deadlock under the policy lock.
            if (event.reason != shutdown) CHECK(cache.verify_invariants());
            log.events.push_back(event);
        });
        CHECK(put(cache, a, {1, 2}, {9, 4}) == inserted);
        survivor = get(cache, a, {1, 2});
        CHECK(put(cache, b, {1}, {8}) == inserted);
        CHECK(put(cache, c, {2}, {7}) == inserted);
        CHECK(put(cache, c, {3}, {6}) == inserted);
        log.take({{b, 8, eviction}});
    }
    log.take({{c, 6, shutdown}, {c, 7, shutdown}});
    CHECK(survivor.matched_tokens() == 2);
    survivor.reset();
    log.take({{a, 4, shutdown}, {a, 9, shutdown}});

    constexpr std::size_t depth = 4096;
    std::vector<Token> tokens(depth, 42);
    std::vector<PageId> ids(depth);
    std::iota(ids.begin(), ids.end(), PageId{1});
    {
        PrefixCache cache({depth}, log.callback());
        CHECK(cache.insert(a, tokens, ids) == inserted);
        CHECK(cache.lookup(a, tokens).matched_tokens() == depth);
        CHECK(cache.verify_invariants());
    }
    CHECK(log.events.size() == depth);
    for (std::size_t i = 0; i < depth; ++i)
        CHECK(log.events[i] == Release{a, ids[i], shutdown});
}

void validation() {
    Log log;
    auto rejects = [](Config config, ReleaseCallback callback) {
        try {
            PrefixCache cache(std::move(config), std::move(callback));
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    CHECK(rejects({0}, log.callback()));
    CHECK(rejects({1, 0}, log.callback()));
    CHECK(rejects({1, 1, 0}, log.callback()));
    CHECK(rejects({1}, {}));
    CHECK(rejects({3, 1, 1, {{1, {2, 1}}}}, log.callback()));
    CHECK(rejects({3, 1, 1, {{1, {1, 2, 0}}}}, log.callback()));
    PrefixCache cache({3, 2}, log.callback());
    CHECK(put(cache, a, {}, {}) == invalid_input);
    CHECK(put(cache, a, {1}, {1}) == invalid_input);
    CHECK(put(cache, a, {1, 2}, {1, 2}) == invalid_input);
    CHECK(put(cache, a, {1, 2}, {1}, {{}, 0}) == invalid_input);
    CHECK(put(cache, a, {1, 2, 3, 4}, {1, 1}) == conflict);
    CHECK(put(cache, a, {1, 2}, {1}) == inserted);
    CHECK(put(cache, b, {1, 2}, {1}) == conflict);
    CHECK(put(cache, a, {3, 4}, {1}) == conflict);
    CHECK(put(cache, a, {1, 2}, {2}) == conflict);
    CHECK(put(cache, a, {1, 2, 3, 4}, {1, 1}) == conflict);
    CHECK(cache.stats().live_pages == 1 && cache.verify_invariants());
    log.take({});
}

void stress() {
    constexpr std::size_t threads = 4;
    constexpr std::size_t operations = 100'000;
    constexpr std::size_t slots = operations * 2;
    constexpr PageId scale = 1024;
    std::vector<PageId> accepted(slots);
    std::vector<std::atomic<PageId>> released(slots);
    std::atomic<Tick> tick{0};
    std::atomic<std::size_t> matches{0};
    std::atomic<std::size_t> audits{0};
    {
        Config config{80, 1, 16};
        for (TenantId i = 0; i < 8; ++i)
            config.tenants.emplace(i, TenantPolicy{2, 14, static_cast<std::uint16_t>(1 + i % 3)});
        PrefixCache cache(config, [&](Release event) {
            const auto slot = static_cast<std::size_t>(event.page_id / scale);
            CHECK(slot < slots);
            CHECK((event.page_id % scale) / 32 == event.ns.tenant_id * 2 + event.ns.adapter_id);
            CHECK(released[slot].exchange(event.page_id + 1) == 0);
        });
        std::barrier start(static_cast<std::ptrdiff_t>(threads));
        std::vector<std::thread> workers;
        for (std::size_t worker = 0; worker < threads; ++worker) {
            workers.emplace_back([&, worker] {
                std::mt19937 rng(static_cast<unsigned>(1234 + worker));
                Lease held;
                start.arrive_and_wait();
                for (std::size_t i = worker; i < operations; i += threads) {
                    NamespaceId ns{rng() % 8, rng() % 2};
                    std::array<Token, 2> key{static_cast<Token>(rng() % 4),
                                             static_cast<Token>(rng() % 4)};
                    // Each admission gets unique slots. Low bits identify the
                    // expected namespace, root and suffix independently.
                    const PageId root = (ns.tenant_id * 2 + ns.adapter_id) * 32 + key[0] * 8;
                    const PageId leaf = root + key[1] + 1;
                    const auto choice = rng() % 100;
                    if (choice < 50) {
                        held = cache.lookup(ns, key);
                        if (held) {
                            ++matches;
                            CHECK(held.pages().size() <= 2 && held.pages()[0] % scale == root);
                            if (held.pages().size() == 2) CHECK(held.pages()[1] % scale == leaf);
                        }
                    } else if (choice < 88) {
                        const auto slot = i * 2;
                        std::array<PageId, 2> ids{slot * scale + root, (slot + 1) * scale + leaf};
                        const auto result = cache.insert(ns, key, ids, {tick.load() + 40});
                        if (result == inserted) {
                            accepted[slot] = ids[0] + 1;
                            accepted[slot + 1] = ids[1] + 1;
                        } else {
                            CHECK(result == conflict || result == no_space || result == expired);
                        }
                    } else if (choice < 97) {
                        cache.evict(1 + (rng() % 2));
                    } else {
                        cache.expire_before(++tick);
                    }
                    for (auto id : held.pages()) CHECK(released[id / scale].load() == 0);
                    if ((i / threads) % 250 == 0) {
                        CHECK(cache.verify_invariants());
                        ++audits;
                    }
                }
            });
        }
        for (auto& worker : workers) worker.join();
        CHECK(cache.verify_invariants());
        CHECK(cache.stats().retired_pages == 0);
    }
    std::size_t total = 0;
    for (std::size_t i = 0; i < slots; ++i) {
        CHECK(accepted[i] == released[i].load());
        if (accepted[i]) ++total;
    }
    CHECK(total > 0 && matches > 0 && audits == 400);
    std::cout << operations << " operations, " << threads << " threads, " << audits + 1
              << " audits, " << total << " pages released exactly once\n";
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view name(argv[1]);
    if (name == "isolation") isolation();
    else if (name == "ttl") ttl();
    else if (name == "refresh") refresh();
    else if (name == "quotas") quotas();
    else if (name == "priority") priority();
    else if (name == "leases") leases();
    else if (name == "ownership") ownership();
    else if (name == "validation") validation();
    else if (name == "stress") stress();
    else return 2;
}
