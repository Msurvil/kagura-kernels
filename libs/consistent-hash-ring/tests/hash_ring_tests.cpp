// SPDX-License-Identifier: MIT
#include "consistent_hash_ring.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace consistent_hash;

constexpr NodeId last_id = std::numeric_limits<NodeId>::max();
constexpr auto last_hash = std::numeric_limits<std::uint64_t>::max();
constexpr std::size_t samples = 100'000;

void check(bool passed, const char* expression, int line) {
    if (!passed) {
        throw std::runtime_error("line " + std::to_string(line) + " failed: " + expression);
    }
}

// Keep checks active under -DNDEBUG.
#define CHECK(...) check(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__, __LINE__)

template<class Exception = std::invalid_argument, class F>
void expect_error(F operation) {
    try {
        operation();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("expected exception");
}

std::vector<NodeId> make_ids(std::size_t count) {
    std::vector<NodeId> ids(count);
    std::iota(ids.begin(), ids.end(), NodeId{0});
    return ids;
}

std::vector<Node> make_nodes(const std::vector<NodeId>& ids) {
    std::vector<Node> result;
    for (const auto id : ids) {
        result.push_back({id});
    }
    return result;
}

void identity() {
    static_assert(hash_prefix("") == 0xc3817c016ba4ff30ULL);
    static_assert(hash_prefix("prefix") == 0xb9c0ec80e59505e3ULL);
    static_assert(hash_prefix(std::string_view("\x00\x80\xff", 3)) == 0x92c239291dfad43dULL);

    const Node nodes[] = {{42}, {7, 2}, {0}, {last_id}};
    const ConsistentHashRing ring(nodes, 4);
    CHECK(ring.route(hash_prefix("")) == 42);
    CHECK(ring.route(hash_prefix("b")) == last_id);
    CHECK(ring.route(0x1a3eaa3c25c3a340ULL) == 7); // exact point is inclusive
    CHECK(ring.route(0x1a3eaa3c25c3a341ULL) == 0);
    CHECK(ring.route(last_hash) == 7);
    CHECK(ring.route(0) == 7);

    const NodeId ids[] = {42, 7, 0, last_id};
    const MaglevRouter table(ids, 17);
    constexpr NodeId expected[] = {42, 0, 7, 7, 42, 42, last_id, last_id, 7, 7,
                                   last_id, 0, 0, last_id, 0, 42, 0};
    for (std::size_t i = 0; i < std::size(expected); ++i) {
        CHECK(table.route(i) == expected[i]);
    }
    CHECK(table.route(hash_prefix("prompt")) == last_id);
}

template<class Router>
void disruption(const Router& original, const Router& bigger, const Router& smaller,
                const Router& reordered, bool is_ring) {
    std::size_t added = 0;
    std::size_t removed = 0;
    for (std::size_t i = 0; i < samples; ++i) {
        const auto key = hash_prefix(std::to_string(i));
        const auto before = original.route(key).value();
        const auto after_add = bigger.route(key).value();
        const auto after_remove = smaller.route(key).value();
        CHECK(before < 16 && after_add < 17 && after_remove < 16 && after_remove != 7);
        CHECK(reordered.route(key) == before);
        if (before != after_add) {
            ++added;
            if (is_ring) {
                CHECK(after_add == 16);
            }
        }
        if (before != after_remove) {
            ++removed;
            if (is_ring) {
                CHECK(before == 7);
            }
        }
    }
    const double add = static_cast<double>(added) / samples;
    const double remove = static_cast<double>(removed) / samples;
    std::cout << "16 -> 17 moved " << added << ", 16 -> 15 moved " << removed
              << " out of " << samples << '\n';
    // A finite Maglev table can also move a small fraction between survivors.
    const double tolerance = is_ring ? 0.004 : 0.010;
    CHECK(std::abs(add - 1.0 / 17) < tolerance);
    CHECK(std::abs(remove - 1.0 / 16) < tolerance);
}

void ring_disruption() {
    auto ids = make_ids(16);
    const ConsistentHashRing original(make_nodes(ids));
    const ConsistentHashRing bigger(make_nodes(make_ids(17)));
    std::reverse(ids.begin(), ids.end());
    const ConsistentHashRing reordered(make_nodes(ids));
    std::erase(ids, 7U);
    const ConsistentHashRing smaller(make_nodes(ids));
    disruption(original, bigger, smaller, reordered, true);
}

void maglev_disruption() {
    auto ids = make_ids(16);
    const MaglevRouter original(ids);
    const MaglevRouter bigger(make_ids(17));
    std::reverse(ids.begin(), ids.end());
    const MaglevRouter reordered(ids);
    std::erase(ids, 7U);
    const MaglevRouter smaller(ids);
    disruption(original, bigger, smaller, reordered, false);
}

void weights() {
    const Node nodes[] = {{0, 1}, {1, 2}, {2, 3}, {3, 4}};
    const ConsistentHashRing ring(nodes);
    std::array<std::size_t, 4> hits{};
    for (std::size_t i = 0; i < samples; ++i) {
        ++hits.at(ring.route(hash_prefix(std::to_string(i))).value());
    }
    for (const auto& node : nodes) {
        const double observed = static_cast<double>(hits[node.id]) / samples;
        std::cout << "weight " << node.weight << " received " << observed << '\n';
        CHECK(std::abs(observed - node.weight / 10.0) < 0.012);
    }
}

void top_k() {
    const Node nodes[] = {{42}, {7, 2}, {0}, {last_id}};
    const ConsistentHashRing ring(nodes, 4);
    const auto key = hash_prefix("prefix");
    CHECK(ring.route_top_k(key, 0).empty());
    CHECK(ring.route_top_k(key, 2) == std::vector<NodeId>({7, 42}));
    CHECK(ring.route_top_k(key, 9) == std::vector<NodeId>({7, 42, 0, last_id}));
    CHECK(ring.route_top_k(last_hash, 4) == std::vector<NodeId>({7, 0, last_id, 42}));

    const auto ids = make_ids(16);
    const ConsistentHashRing larger(make_nodes(ids));
    for (std::size_t i = 0; i < 1000; ++i) {
        const auto hash = hash_prefix(std::to_string(i));
        auto all = larger.route_top_k(hash, ids.size());
        CHECK(all.front() == larger.route(hash));
        const auto first = larger.route_top_k(hash, 3);
        CHECK(first.size() == 3 && std::equal(first.begin(), first.end(), all.begin()));
        std::sort(all.begin(), all.end());
        CHECK(all == ids);
    }
}

void bounded() {
    const Node nodes[] = {{42}, {7, 2}, {0}, {last_id}};
    const ConsistentHashRing ring(nodes, 4);
    const auto key = hash_prefix("prefix"); // clockwise order 7, 42, 0, last_id
    using Loads = std::array<std::uint32_t, 4>;
    CHECK(ring.route_bounded(key, Loads{}, 1.0) == 7);
    // With ten projected requests the weighted caps in input order are 2, 4, 2, 2.
    CHECK(ring.route_bounded(key, Loads{2, 3, 2, 2}, 1.0) == 7);
    CHECK(ring.route_bounded(key, Loads{1, 4, 2, 2}, 1.0) == 42);
    CHECK(ring.route_bounded(key, Loads{2, 4, 1, 2}, 1.0) == 0);
    CHECK(ring.route_bounded(key, Loads{2, 4, 1, 2}, 1.25) == 7);
    CHECK(ring.route_bounded(key, Loads{1, 99, 0, 1}, 1.0, Loads{9, 0, 9, 9}) == 0);
    CHECK(!ring.route_bounded(key, Loads{}, 1.25, Loads{}));
    CHECK(!ring.route_bounded(key, Loads{2, 3, 2, 2}, 2.0, Loads{2, 3, 2, 2}));
    CHECK(!ring.route_bounded(key, Loads{last_id, last_id, last_id, last_id}, 2.0));
    // One worker has a free hard slot but is already above its weighted cap.
    CHECK(!ring.route_bounded(key, Loads{5, 1, 1, 1}, 1.0, Loads{8, 1, 1, 1}));
    CHECK(ring.route_bounded(last_hash, Loads{}, 1.0, Loads{0, 0, 0, 1}) == last_id);

    // Decimal slack at an integer boundary must not grant an extra slot.
    const Node equal[] = {{42}, {7}, {0}, {last_id}};
    const ConsistentHashRing even(equal, 4);
    const auto primary = even.route(key).value();
    Loads at_cap{48, 48, 48, 48};
    for (std::size_t i = 0; i < at_cap.size(); ++i) {
        if (equal[i].id == primary) {
            at_cap[i] = 55; // 1.1 * 200 / 4
        }
    }
    CHECK(even.route_bounded(key, at_cap, 1.1).value() != primary);
}

void zipf() {
    constexpr std::size_t workers = 16;
    const ConsistentHashRing ring(make_nodes(make_ids(workers)));
    std::array<std::uint32_t, workers> loads{};
    std::array<std::uint32_t, workers> plain{};
    std::array<std::uint64_t, 1024> keys{};
    std::array<double, 1024> frequencies{};
    for (std::size_t i = 0; i < keys.size(); ++i) {
        keys[i] = hash_prefix(std::to_string(i));
        frequencies[i] = std::pow(static_cast<double>(i + 1), -1.3);
    }
    std::mt19937_64 rng(1234);
    std::discrete_distribution<std::size_t> rank(frequencies.begin(), frequencies.end());
    std::size_t spills = 0;
    for (std::size_t t = 1; t <= samples; ++t) {
        const auto key = keys[rank(rng)];
        const auto primary = ring.route(key).value();
        ++plain.at(primary);
        const auto chosen = ring.route_bounded(key, loads, 1.25).value();
        const auto cap = (5 * t + 4 * workers - 1) / (4 * workers);
        if (chosen != primary) {
            CHECK(loads[primary] >= cap);
            ++spills;
        }
        ++loads.at(chosen);
        CHECK(*std::max_element(loads.begin(), loads.end()) <= cap);
    }
    const auto peak = *std::max_element(plain.begin(), plain.end());
    std::cout << "Zipf peak " << peak << ", bounded peak "
              << *std::max_element(loads.begin(), loads.end()) << ", spills " << spills << '\n';
    CHECK(peak > samples / 5);
    CHECK(spills > samples / 8);
}

void maglev_balance() {
    for (const auto m : {2U, 17U, 1009U, 65537U}) {
        const auto ids = make_ids(std::min(16U, m));
        const MaglevRouter router(ids, m);
        std::vector<std::size_t> hits(ids.size());
        for (std::uint64_t i = 0; i < m; ++i) {
            const auto id = router.route(i).value();
            ++hits.at(id);
            CHECK(router.route(i + m) == id);
        }
        const auto [lo, hi] = std::minmax_element(hits.begin(), hits.end());
        CHECK(*lo == m / ids.size() && *hi - *lo <= 1);
        CHECK(router.route(last_hash) == router.route(last_hash % m));
    }
}

void edges() {
    const ConsistentHashRing empty({});
    CHECK(!empty.route(0));
    CHECK(empty.route_top_k(0, 1).empty());
    CHECK(!empty.route_bounded(0, {}, 1.25));
    CHECK(!MaglevRouter({}).route(0));

    const Node one[] = {{last_id}};
    const ConsistentHashRing single(one, 1);
    CHECK(single.route(0) == last_id && single.route(last_hash) == last_id);
    CHECK(single.route_top_k(0, 3) == std::vector<NodeId>{last_id});
    CHECK(MaglevRouter(std::array{last_id}, 2).route(1) == last_id);

    expect_error([&] { ConsistentHashRing invalid(one, 0); });
    expect_error([] { ConsistentHashRing invalid(std::array{Node{1, 0}}); });
    expect_error([] { ConsistentHashRing invalid(std::array{Node{1}, Node{1, 2}}); });
    expect_error<std::length_error>([] { ConsistentHashRing invalid(std::array{Node{1, last_id}}, 2); });
    expect_error([&] { (void)single.route_bounded(0, {}, 1.0); });
    expect_error([&] { (void)single.route_bounded(0, std::array{0U}, 1.0, std::array{1U, 2U}); });
    for (double factor : {0.99, std::numeric_limits<double>::infinity(),
                          std::numeric_limits<double>::quiet_NaN()}) {
        expect_error([&] { (void)single.route_bounded(0, std::array{0U}, factor); });
    }
    for (auto m : {0U, 1U, 4U, 49U, 65535U}) {
        expect_error([&] { MaglevRouter invalid({}, m); });
    }
    expect_error([] { MaglevRouter invalid(std::array{1U, 1U}); });
    expect_error([] { MaglevRouter invalid(make_ids(3), 2); });
}

} // namespace

int main(int argc, char** argv) {
    struct Test {
        std::string_view name;
        void (*run)();
    };
    constexpr Test tests[] = {
        {"identity", identity}, {"ring_disruption", ring_disruption}, {"weights", weights},
        {"top_k", top_k}, {"bounded", bounded}, {"zipf", zipf},
        {"maglev_balance", maglev_balance}, {"maglev_disruption", maglev_disruption},
        {"edges", edges}
    };
    for (const auto& test : tests) {
        if (argc == 2 && test.name == argv[1]) {
            try {
                test.run();
                return 0;
            } catch (const std::exception& error) {
                std::cerr << test.name << " failed: " << error.what() << '\n';
                return 1;
            }
        }
    }
    std::cerr << "expected a known test name\n";
    return 2;
}
