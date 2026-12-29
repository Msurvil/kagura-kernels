#include "spec_draft/report.hpp"
#include "check.hpp"

#include <limits>

using namespace spec_draft;

namespace {

void check_restart(std::size_t width, std::size_t length) {
    RoundProfiler source({345, width, 0.1734567890123456});
    RoundProfiler target({1});
    const auto sample = [width](std::size_t i) -> Round {
        const auto k = i % 13;
        const auto a = (i / width) % 2 ? k : 0;
        return {k, a, i, 321, i % 5, 6, i % 3 ? "text" : "code"};
    };
    for (std::size_t i = 0; i < length; ++i) CHECK(source.ingest(sample(i)) == Status::ok);

    const auto bytes = serialize(source);
    CHECK(restore(bytes, target));
    CHECK(serialize(target) == bytes);
    CHECK(target.drift() == source.drift());
    CHECK(to_json(target) == to_json(source));
    CHECK(to_csv(target) == to_csv(source));
    for (auto i = length; i < length + 2 * width + 1; ++i) {
        CHECK(source.ingest(sample(i)) == Status::ok);
        CHECK(target.ingest(sample(i)) == Status::ok);
        CHECK(target.drift() == source.drift());
    }
    CHECK(serialize(target) == serialize(source));
}

} // namespace

int main() {
    for (auto n : {0u, 3u, 7u, 11u, 14u, 16u, 42u, 107u}) check_restart(7, n);
    check_restart(1, 11);
    check_restart(max_window, 3 * max_window + 1);

    RoundProfiler original({1});
    constexpr auto large = std::numeric_limits<std::uint64_t>::max();
    CHECK(original.ingest({1, 1, 0, large}) == Status::ok);
    const auto good = serialize(original);
    RoundProfiler other({123});
    CHECK(restore(good, other));
    CHECK(other.totals().time.verify_us == large);
    for (std::size_t i = 0; i < good.size(); ++i) {
        CHECK(!restore(std::span(good).first(i), other));
        auto bad = good;
        bad[i] ^= std::byte{1};
        CHECK(!restore(bad, other));
    }
    auto trailing = good;
    trailing.push_back(std::byte{0});
    CHECK(!restore(trailing, other));
    CHECK(serialize(other) == good);
}
