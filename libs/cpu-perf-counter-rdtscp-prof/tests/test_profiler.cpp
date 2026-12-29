#include "check.hpp"
#include "rdtscp_prof/profiler.hpp"

#include <cmath>
#include <string>
#include <type_traits>

namespace prof = rdtscp_prof;

int main() {
    static_assert(!std::is_copy_constructible_v<prof::CycleScope>);
    static_assert(!std::is_move_constructible_v<prof::CycleScope>);
    static_assert(std::is_nothrow_destructible_v<prof::CycleScope>);
    prof::CycleProfiler<0> empty;
    CHECK(empty.add_bucket("none") == prof::invalid_bucket);
    CHECK(!empty.record_ticks(0, 1));
    { const auto noop = empty.scope(0); }

    prof::CycleProfiler<4> p;
    CHECK(p.add_bucket("") == prof::invalid_bucket);
    CHECK(p.add_bucket("a/b") == prof::invalid_bucket);
    CHECK(p.add_bucket("a\nb") == prof::invalid_bucket);
    CHECK(p.add_bucket("bad parent", 0) == prof::invalid_bucket);
    std::string label(prof::max_name_length + 1, 'x');
    CHECK(p.add_bucket(label) == prof::invalid_bucket);
    label.pop_back();
    const auto parent = p.add_bucket(label);
    label.clear();
    CHECK(p.row(parent).bucket_name.size() == prof::max_name_length);
    const auto child = p.add_bucket("child", parent);
    const auto nested = p.add_bucket("child", child);
    const auto other = p.add_bucket("child");
    CHECK(p.size() == 4 && child != nested && other != child);
    CHECK(p.add_bucket("child", parent) == child);
    CHECK(p.add_bucket("excess") == prof::invalid_bucket);
    CHECK(p.histogram(4) == nullptr && p.row(4).count == 0);
    CHECK(!p.record_ticks(prof::invalid_bucket, 123));
    { const auto noop = p.scope(prof::invalid_bucket); }

    CHECK(p.record_ticks(child, 25));
    CHECK(p.row(child).pct_of_parent == 0);
    CHECK(p.record_ticks(parent, 100));
    CHECK(p.record_ticks(child, 15));
    CHECK(p.row(parent).pct_of_parent == 100);
    const auto row = p.row(child);
    const double scale = 0.001 / prof::tsc_ghz();
    CHECK(row.count == 2 && row.pct_of_parent == 40);
    CHECK(std::abs(row.total_ms - 40 * scale / 1000) < 1e-12);
    CHECK(std::abs(row.mean_us - 20 * scale) < 1e-12);
    CHECK(row.p50_us == 15 * scale && row.max_us == 25 * scale);
    CHECK(row.p95_us == row.max_us && row.p99_us == row.max_us);
    p.reset();
    CHECK(p.size() == 4 && p.row(child).count == 0);
    CHECK(p.row(child).max_us == 0 && p.row(child).pct_of_parent == 0);
    try {
        const auto outer = p.scope(parent);
        auto steps = p.sequence();
        { const auto skip = steps.scope(prof::invalid_bucket); }
        for (unsigned i = 0; i < 3; ++i) {
            const auto step = steps.scope(child);
            if (i == 2) {
                throw 1;
            }
        }
    } catch (int) {
    }
    CHECK(p.row(parent).count == 1 && p.row(child).count == 3);
    CHECK(p.row(parent).total_ms >= p.row(child).total_ms);
    { prof::CycleScope scope(p, other); }
    CHECK(p.row(other).count == 1);
}
