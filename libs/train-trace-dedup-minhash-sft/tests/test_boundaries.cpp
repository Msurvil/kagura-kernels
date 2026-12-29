#include "check.hpp"
#include "trace_dedup/splitter.hpp"

#include <array>
#include <limits>
#include <stdexcept>

using namespace trace_dedup;

int main() {
    using Invalid = std::invalid_argument;
    using Short = std::length_error;
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    constexpr auto infinity = std::numeric_limits<double>::infinity();

    CHECK(normalize_into("", {}).empty());
    std::array<char, 6> buf{'?', '?', '?', '?', '?', '!'};
    CHECK(normalize_into("x+y", std::span(buf).first(5)) == "x + y");
    expect_throw<Short>([&] { (void)normalize_into("x+y", std::span(buf).first(4)); });
    CHECK(buf.back() == '!');
    std::array<Shingle, 2> out{0, 123};
    CHECK(shingles_into("a b c", out, {limit}).size() == 1);
    CHECK(shingles_into("", {}, {limit, Unit::byte}).empty());
    expect_throw<Short>([&] { (void)shingles_into("abc", std::span(out).first(1), {2, Unit::byte}); });
    CHECK(out.back() == 123);
    expect_throw<Short>([] { (void)shingles_into("a", {}); });
    expect_throw<Invalid>([] { (void)shingles_into("", {}, {0}); });

    for (auto value : {-0.01, 0.0, 1.01, infinity, nan}) {
        Config config;
        config.threshold = value;
        expect_throw<Invalid>([&] { (void)Deduplicator(config); });
    }
    for (auto bands : {std::size_t{0}, std::size_t{3}, std::size_t{129}, limit}) {
        Config config;
        config.bands = bands;
        expect_throw<Invalid>([&] { (void)Deduplicator(config); });
    }
    Config config;
    config.rows = limit;
    expect_throw<Invalid>([&] { (void)Deduplicator(config); });
    config.rows = 0;
    expect_throw<Invalid>([&] { (void)Deduplicator(config); });
    config.rows = 4;
    config.shingling.k = 0;
    expect_throw<Invalid>([&] { (void)Deduplicator(config); });
    expect_throw<Invalid>([] { (void)ClusterSplitter({}, {0, 0, 0}); });

    const ClusterSplitter splitter;
    CHECK(splitter.split({}).partition.empty());
    const Trace singleton[] = {{"only", ""}};
    CHECK(splitter.split(singleton).representatives == std::vector<std::size_t>{0});
    const Trace duplicate[] = {{"id", "x"}, {"id", "y"}};
    const Trace empty_id[] = {{"", "x"}};
    expect_throw<Invalid>([&] { (void)splitter.split(duplicate); });
    expect_throw<Invalid>([&] { (void)splitter.split(empty_id); });
    for (auto score : {nan, infinity, -infinity}) {
        const Trace bad[] = {{"a", "x", score}};
        expect_throw<Invalid>([&] { (void)splitter.split(bad); });
    }
    const auto max_weight = std::numeric_limits<std::uint32_t>::max();
    CHECK(ClusterSplitter({}, {max_weight, max_weight, 2}).split(singleton).groups == 1);
}
