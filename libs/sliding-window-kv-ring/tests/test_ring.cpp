// SPDX-License-Identifier: MIT
#include <swa/ring.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <random>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

#define CHECK(...) do { if (!(__VA_ARGS__)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed " #__VA_ARGS__); } while (false)

template<class Error, class F>
void expect_throw(F operation) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("missing expected exception");
}

struct KV {
    std::uint64_t key;
    std::uint64_t value;
    bool operator==(const KV&) const = default;
};

using Ring = swa::Ring<KV>;
using swa::Location;
using swa::Span;
using swa::VisibleRange;

static_assert(std::ranges::forward_range<decltype(std::declval<const Ring&>().spans())>);

KV record(std::uint64_t n) {
    return {n, ~n};
}

void fill(Ring& ring, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        ring.append(record(ring.total_tokens()));
    }
}

template<class T>
std::vector<std::byte> snapshot(const swa::Ring<T>& ring) {
    std::vector<std::byte> bytes;
    for (std::size_t i = 0; i < ring.page_count(); ++i) {
        const auto page = std::as_bytes(ring.page(i));
        bytes.insert(bytes.end(), page.begin(), page.end());
    }
    CHECK(bytes.size() == ring.capacity() * sizeof(T));
    return bytes;
}

void pre_wrap() {
    Ring ring({3, 5, 2});
    CHECK(ring.verify_invariants());
    CHECK(ring.capacity() == 8 && ring.page_count() == 5);
    CHECK(ring.page(1).size() == 1 && ring.page(4).size() == 1);
    CHECK(ring.spans().empty());
    CHECK(ring.visible_range() == VisibleRange{{0, 0}, {0, 0}});
    CHECK(ring.append(record(0)) == Location{0, 0});
    fill(ring, 1);
    CHECK(ring.visible_range() == VisibleRange{{0, 2}, {2, 2}});
    fill(ring, 1);
    CHECK(ring.visible_range() == VisibleRange{{0, 3}, {3, 3}});
    CHECK(ring.append(record(3)) == Location{2, 0});
    fill(ring, 2);
    CHECK(ring.visible_range() == VisibleRange{{0, 3}, {3, 6}});
    CHECK(std::ranges::equal(ring.spans(), std::array{
        Span{0, 0, 0, 2}, Span{2, 1, 0, 1}, Span{3, 2, 0, 2}, Span{5, 3, 0, 1}}));
    expect_throw<std::out_of_range>([&] { (void)ring.at(6); });
    expect_throw<std::out_of_range>([&] { (void)ring.page(5); });
    CHECK(ring.verify_invariants());
}

void exact_wrap() {
    Ring ring({3, 5, 2});
    fill(ring, 8);
    CHECK(ring.visible_range() == VisibleRange{{0, 3}, {3, 8}});
    CHECK(ring.locate(7) == Location{4, 0});
    CHECK(ring.append(record(8)) == Location{2, 0});
    CHECK(ring.visible_range() == VisibleRange{{0, 3}, {4, 9}});
    expect_throw<std::out_of_range>([&] { (void)ring.locate(3); });
    CHECK(std::ranges::equal(ring.spans(), std::array{
        Span{0, 0, 0, 2}, Span{2, 1, 0, 1}, Span{4, 2, 1, 1},
        Span{5, 3, 0, 2}, Span{7, 4, 0, 1}, Span{8, 2, 0, 1}}));
    fill(ring, 4);
    CHECK(ring.visible_range() == VisibleRange{{0, 3}, {8, 13}});
    CHECK(ring.locate(8) == Location{2, 0});
    CHECK(ring.verify_invariants());

    Ring single({0, 1, 64});
    single.append(record(9));
    single.append(single.at(0));
    CHECK(single.at(1) == record(9));
    CHECK(single.visible_range() == VisibleRange{{0, 0}, {1, 2}});
    CHECK(std::ranges::equal(single.spans(), std::array{Span{1, 0, 0, 1}}));
    CHECK(single.verify_invariants());
}

void multi_wrap() {
    Ring ring({0, 17, 5});
    const auto* start = ring.page(0).data();
    for (std::size_t n = 0; n < 10 * 17; ++n) {
        ring.append(record(n));
        CHECK(ring.capacity() == 17 && ring.page_count() == 4);
        CHECK(start == ring.page(0).data());
        CHECK(ring.verify_invariants());
        for (std::size_t age = 0; age <= (std::min)(n, std::size_t{16}); ++age) {
            CHECK(ring.at(n - age) == record(n - age));
        }
    }
    expect_throw<std::out_of_range>([&] { (void)ring.at(152); });
}

void sinks() {
    Ring ring({7, 3, 4, 3});
    fill(ring, 7);
    const auto* prefix = ring.page(0).data();
    fill(ring, 3000);
    CHECK(ring.visible_range() == VisibleRange{{0, 7}, {3004, 3007}});
    CHECK(ring.page(0).data() == prefix);
    CHECK(ring.page_count() == 3);
    for (std::size_t i = 0; i < 7; ++i) {
        CHECK(ring.at(i) == record(i));
        CHECK(ring.locate(i) == Location{i / 4, i % 4});
    }
    CHECK(ring.verify_invariants());
}

void acceptance(std::size_t k) {
    // Start in the prefix, during prefill, exactly at capacity and mid-wrap.
    for (const auto n : {0U, 2U, 5U, 8U, 11U, 57U}) {
        Ring ring({3, 5, 2, 5});
        Ring expected(ring.config());
        fill(ring, n);
        fill(expected, n);
        ring.begin_spec();
        for (std::size_t i = 0; i < 5; ++i) {
            const auto token = record(9000 + i);
            const auto loc = ring.append_draft(token);
            CHECK(ring.locate(n + i) == loc && ring.at(n + i) == token);
            CHECK(ring.committed_tokens() == n && ring.draft_size() == i + 1);
            CHECK(ring.verify_invariants());
            if (i < k) {
                expected.append(token);
            }
        }
        ring.commit_accepted(k);
        CHECK(!ring.in_spec() && ring.total_tokens() == n + k);
        CHECK(ring.draft_size() == 0 && ring.committed_tokens() == n + k);
        CHECK(ring.verify_invariants());
        CHECK(snapshot(ring) == snapshot(expected));
        CHECK(std::ranges::equal(ring.spans(), expected.spans()));
        CHECK(ring.append(record(42)) == expected.append(record(42)));
        CHECK(snapshot(ring) == snapshot(expected));
    }
}

void nested_reject() {
    // Include padding in the comparison, along with values from evicted slots.
    struct Padded {
        std::uint8_t key;
        std::uint64_t value;
    };
    swa::Ring<Padded> ring({2, 4, 3, 4});
    Padded token{};
    for (int i = 0; i < 13; ++i) {
        std::memset(&token, i, sizeof(token));
        ring.append(token);
    }
    const auto before = snapshot(ring);
    ring.begin_spec();
    for (int i = 0; i < 4; ++i) {
        std::memset(&token, 200 + i, sizeof(token));
        ring.append_draft(token);
    }
    const auto staged = snapshot(ring);
    CHECK(before != staged);
    expect_throw<std::logic_error>([&] { ring.begin_spec(); });
    expect_throw<std::logic_error>([&] { ring.append(token); });
    expect_throw<std::length_error>([&] { ring.append_draft(token); });
    expect_throw<std::out_of_range>([&] { ring.commit_accepted(5); });
    CHECK(ring.in_spec() && ring.draft_size() == 4 && ring.verify_invariants());
    CHECK(snapshot(ring) == staged);
    ring.rollback();
    CHECK(ring.total_tokens() == 13 && !ring.in_spec() && ring.verify_invariants());
    CHECK(snapshot(ring) == before);
    expect_throw<std::logic_error>([&] { ring.append_draft(token); });
    expect_throw<std::logic_error>([&] { ring.commit_accepted(0); });
    expect_throw<std::logic_error>([&] { ring.rollback(); });
    ring.begin_spec();
    ring.commit_accepted(0);
    CHECK(snapshot(ring) == before);
}

void invalid_config() {
    constexpr auto max_size = (std::numeric_limits<std::size_t>::max)();
    for (const auto config : std::array{
             swa::Config{0, 0, 1}, swa::Config{1, 4, 0}, swa::Config{1, 4, 2, 0},
             swa::Config{1, 4, 2, 5}, swa::Config{max_size, 1, 2}, swa::Config{0, max_size, 2}}) {
        expect_throw<std::invalid_argument>([&] { Ring bad(config); });
    }
    Ring ring({2, 5, max_size});
    fill(ring, 15);
    CHECK(ring.page_count() == 2 && ring.verify_invariants());
    constexpr auto last = (std::numeric_limits<swa::Position>::max)();
    CHECK(ring.visible_range(last) == VisibleRange{{0, 2}, {last - 5, last}});
    expect_throw<std::out_of_range>([&] { (void)ring.locate(last); });
}

// The oracle retains every logical record. Acceptance only truncates its suffix.
void compare(const Ring& ring, const std::vector<KV>& oracle, std::size_t committed) {
    const auto c = ring.config();
    const auto total = oracle.size();
    const auto prefix = (std::min)(total, c.sink_tokens);
    const auto count = (std::min)(total, c.sink_tokens + c.window_size);
    const auto skipped = total - count;
    CHECK(ring.total_tokens() == total && ring.committed_tokens() == committed);
    CHECK(ring.visible_range() == VisibleRange{{0, prefix}, {skipped + prefix, total}});
    CHECK(ring.capacity() == c.sink_tokens + c.window_size);
    CHECK(ring.verify_invariants());

    const auto sink_pages = (c.sink_tokens + c.page_size - 1) / c.page_size;
    const auto window_pages = (c.window_size + c.page_size - 1) / c.page_size;
    CHECK(ring.page_count() == sink_pages + window_pages);
    std::size_t seen = 0;
    for (const auto span : ring.spans()) {
        const auto page = ring.page(span.physical_page);
        CHECK(span.count > 0 && span.slot_offset + span.count <= page.size());
        CHECK(span.slot_offset + span.count == page.size() ||
              span.logical_begin + span.count == total);
        for (std::size_t i = 0; i < span.count; ++i, ++seen) {
            const auto pos = seen < prefix ? seen : skipped + seen;
            CHECK(pos < total && pos == span.logical_begin + i);
            const bool sink = pos < prefix;
            const auto local = sink ? pos : (pos - prefix) % c.window_size;
            const auto id = (sink ? 0 : sink_pages) + local / c.page_size;
            CHECK(span.physical_page == id && span.slot_offset + i == local % c.page_size);
            CHECK(page[span.slot_offset + i] == oracle[pos]);
            CHECK(ring.at(pos) == oracle[pos]);
            CHECK(ring.locate(pos) == Location{span.physical_page, span.slot_offset + i});
        }
    }
    CHECK(seen == count);
    if (skipped > 0) {
        CHECK(!ring.visible_range().contains(skipped + prefix - 1));
    }
}

void fuzz() {
    std::mt19937 random(0x51A5EEDU);
    const std::array configs{
        swa::Config{0, 1, 1, 1}, swa::Config{0, 23, 7, 23}, swa::Config{3, 17, 4, 8},
        swa::Config{9, 5, 32, 5}, swa::Config{8, 32, 8, 16}};
    for (const auto config : configs) {
        Ring ring(config);
        std::vector<KV> oracle;
        std::size_t committed = 0;
        bool active = false;
        for (int step = 0; step < 10000; ++step) {
            const auto token = record(random());
            const auto drafted = oracle.size() - committed;
            if (!active) {
                if (random() % 4 == 0) {
                    ring.begin_spec();
                    active = true;
                } else {
                    ring.append(token);
                    oracle.push_back(token);
                    ++committed;
                }
            } else if (drafted < config.max_draft && random() % 4 != 0) {
                ring.append_draft(token);
                oracle.push_back(token);
            } else {
                if (random() % 3 == 0) {
                    ring.rollback();
                } else {
                    const auto accepted = random() % (drafted + 1);
                    ring.commit_accepted(accepted);
                    committed += accepted;
                }
                oracle.resize(committed);
                active = false;
            }
            CHECK(ring.in_spec() == active);
            compare(ring, oracle, committed);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        return 2;
    }
    const std::string_view name = argv[1];
    try {
        if (name == "pre_wrap") pre_wrap();
        else if (name == "exact_wrap") exact_wrap();
        else if (name == "multi_wrap") multi_wrap();
        else if (name == "sinks") sinks();
        else if (name == "zero_accept") acceptance(0);
        else if (name == "partial_accept") acceptance(2);
        else if (name == "full_accept") acceptance(5);
        else if (name == "nested_reject") nested_reject();
        else if (name == "invalid_config") invalid_config();
        else if (name == "fuzz") fuzz();
        else return 2;
    } catch (const std::exception& error) {
        std::cerr << name << " failed at " << error.what() << '\n';
        return 1;
    }
}
