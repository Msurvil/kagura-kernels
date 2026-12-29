#include "spec_draft/report.hpp"
#include "check.hpp"

#include <limits>
#include <stdexcept>
#include <string>

using namespace spec_draft;

int main() {
    for (auto config : {Config{0}, Config{1, 0}, Config{1, max_window + 1}, Config{1, 1, 0.0},
                        Config{1, 1, 1.01}, Config{1, 1, std::numeric_limits<double>::quiet_NaN()}}) {
        CHECK(!config.valid());
        try {
            RoundProfiler invalid(config);
            CHECK(false);
        } catch (const std::invalid_argument&) {}
    }

    RoundProfiler p({100, max_window, 1});
    CHECK(p.totals().mean_committed() == 0 && p.speedup() == 0);
    CHECK(p.totals().alpha() == 0 && p.totals().accepted_fraction() == 0);
    CHECK(p.totals().time.share(0) == 0 && p.analyze().geometric_mean_committed == 0);
    CHECK(p.by_depth().size() == 1 && p.phases().empty());
    CHECK(p.ingest({0, 0, 0, 0}) == Status::ok);
    CHECK(p.totals().tokens_per_second() == 0 && p.speedup() == 0);
    CHECK(p.analyze().geometric_mean_committed == 1);
    const auto before = serialize(p);
    CHECK(p.ingest({max_depth + 1, 0, 0, 0}) == Status::invalid_depth);
    CHECK(p.ingest({1, 2, 0, 0}) == Status::invalid_acceptance);
    CHECK(p.ingest({0, 0, 0, 0, 0, 0, "a\nb"}) == Status::invalid_tag);
    CHECK(p.ingest({0, 0, 0, 0, 0, 0, std::string(max_tag_bytes + 1, 'a')}) == Status::invalid_tag);
    constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
    CHECK(p.ingest({0, 0, limit, 0, 0, 1, "invalid"}) == Status::overflow);
    CHECK(serialize(p) == before);

    CHECK(p.ingest({max_depth, max_depth, limit - 1, 0, 1, 0, std::string(max_tag_bytes, 'z')})
          == Status::ok);
    CHECK(p.totals().time.total_us() == limit);
    CHECK(p.by_accepted()[max_depth].committed() == max_depth + 1);
    CHECK(p.analyze().positions[max_depth].alpha() == 1);
    CHECK(p.ingest({0, 0, 0, 1, 0, 0, "extra"}) == Status::overflow);
    CHECK(p.phases().size() == 2 && p.totals().rounds == 2);

    for (std::size_t i = 2; i < max_phases; ++i) {
        CHECK(p.ingest({1, 0, 0, 0, 0, 0, std::to_string(i)}) == Status::ok);
    }
    const auto full = serialize(p);
    CHECK(p.ingest({1, 0, 0, 0, 0, 0, "extra"}) == Status::phase_limit);
    CHECK(serialize(p) == full && restore(full, p));
    CHECK(p.ingest({0, 0, 0, 0, 0, 0, "2"}) == Status::ok);
    CHECK(p.phases()[2].totals.rounds == 2);

    RoundProfiler all_rejected({10});
    CHECK(all_rejected.ingest({max_depth, 0, 0, 1}) == Status::ok);
    const auto a = all_rejected.analyze();
    CHECK(a.fitted_alpha == 0 && a.geometric_mean_committed == 1);
    CHECK(!a.positions[2].reached && a.positions[2].alpha() == 0);
}
