#include "spec_draft/profiler.hpp"
#include "check.hpp"

#include <string>

using namespace spec_draft;

int main() {
    RoundProfiler p({45});
    std::string tag = "prose";
    const Round first{3, 3, 20, 60, 20, 0, tag};
    CHECK(first.committed() == 4);
    CHECK(p.ingest(first) == Status::ok);
    tag[0] = 'x';
    CHECK(p.ingest({3, 1, 20, 40, 10, 10, "code"}) == Status::ok);
    CHECK(p.ingest({2, 0, 10, 30, 5, 15, "code"}) == Status::ok);
    CHECK(p.ingest({1, 1, 5, 30, 5, 0, "prose"}) == Status::ok);
    CHECK(p.ingest({0, 0, 0, 20}) == Status::ok);

    const auto& t = p.totals();
    CHECK(t == Totals{5, 9, 5, 2, {55, 180, 40, 25}});
    CHECK(t.committed() == 10 && t.mean_committed() == 2.0);
    CHECK(near(t.accepted_fraction(), 5.0 / 9));
    CHECK(near(t.time.share(t.time.verify_us), 0.6));
    CHECK(near(t.tokens_per_second(), 10e6 / 300));
    CHECK(near(p.speedup(), 1.5));
    CHECK(p.phases().size() == 3);
    CHECK(p.phases()[0].tag() == "prose");
    CHECK(p.phases()[0].totals == Totals{2, 4, 4, 0, {25, 90, 25, 0}});
    CHECK(p.phases()[1].totals.time.rollback_us == 25);
    CHECK(p.phases()[2].tag().empty());
    CHECK(p.by_depth()[3] == Totals{2, 6, 4, 1, {40, 100, 30, 10}});
    const auto bins = p.by_accepted();
    CHECK(bins.size() == 4);
    CHECK(bins[0].rounds == 2 && bins[1].rounds == 2 && !bins[2].rounds && bins[3].rounds == 1);
    CHECK(bins[0].time.total_us() == 80 && bins[1].time.total_us() == 120);

    const auto analysis = p.analyze();
    const auto& pos = analysis.positions;
    CHECK(pos[1].offered == 4 && pos[1].reached == 4 && pos[1].accepted == 3);
    CHECK(pos[2].offered == 3 && pos[2].reached == 2 && pos[2].accepted == 1);
    CHECK(pos[3].offered == 2 && pos[3].reached == 1 && pos[3].accepted == 1);
    CHECK(pos[1].alpha() == 0.75 && pos[2].alpha() == 0.5 && pos[3].alpha() == 1.0);
    CHECK(near(pos[2].survival(), 1.0 / 3) && pos[3].survival() == 0.5);
    const auto a = 5.0 / 7;
    CHECK(near(analysis.fitted_alpha, a));
    CHECK(near(pos[3].geometric_survival, a * a * a));
    CHECK(near(analysis.geometric_mean_committed, 1 + (4*a + 3*a*a + 2*a*a*a) / 5));

    // Exactly geometric observations with right censoring at K = 2.
    RoundProfiler geometric({100});
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK(geometric.ingest({2, i < 2 ? 0 : i - 1, 0, 1}) == Status::ok);
    }
    const auto fit = geometric.analyze();
    CHECK(fit.fitted_alpha == 0.5);
    CHECK(fit.positions[1].geometric_survival == fit.positions[1].survival());
    CHECK(fit.positions[2].geometric_survival == fit.positions[2].survival());
    CHECK(fit.geometric_mean_committed == geometric.totals().mean_committed());
}
