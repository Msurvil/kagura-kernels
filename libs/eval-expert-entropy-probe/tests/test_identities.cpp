#include "check.hpp"
#include "entropy_probe/analysis.hpp"

#include <vector>

int main() {
    for (std::size_t width : {2u, 3u, 10u, 11u, 64u, 257u}) {
        entropy_probe::Probe probe(2, width);
        entropy_probe::Analyzer analyzer(width);
        CHECK(probe.add_histogram(0, std::vector<entropy_probe::Count>(width, 123)));
        CHECK(probe.record(1, width - 1));
        const double e = static_cast<double>(width);
        const auto uniform = analyzer.analyze(probe, 0).value();
        CHECK(uniform.total == 123 * width);
        CHECK(test::close(uniform.entropy, std::log(e)));
        CHECK(uniform.normalized_entropy == 1.0);
        CHECK(uniform.normalized_perplexity == 1.0);
        CHECK(uniform.effective_experts == e);
        CHECK(uniform.gini == 0.0);
        CHECK(uniform.cv == 0.0);
        CHECK(test::close(uniform.top1_share, 1.0 / e));
        CHECK(test::close(uniform.top10pct_share, std::ceil(e / 10.0) / e));
        CHECK(uniform.dead_count == 0 && !uniform.collapsed);
        CHECK(uniform.zipf && uniform.zipf->alpha == 0.0 && !uniform.zipf->r_squared);

        const auto collapse = analyzer.analyze(probe, 1).value();
        CHECK(collapse.entropy == 0.0);
        CHECK(collapse.normalized_entropy == 0.0);
        CHECK(collapse.effective_experts == 1.0);
        CHECK(collapse.normalized_perplexity == 1.0 / e);
        CHECK(collapse.gini == (e - 1.0) / e);
        CHECK(test::close(collapse.cv, std::sqrt(e - 1.0)));
        CHECK(collapse.top1_share == 1.0 && collapse.top10pct_share == 1.0);
        CHECK(collapse.collapsed && collapse.dead_count == width - 1);
        CHECK(!collapse.zipf);
    }

    entropy_probe::Probe singleton(1, 1);
    entropy_probe::Analyzer analyzer(1);
    CHECK(singleton.record(0, 0));
    const auto only = analyzer.analyze(singleton, 0).value();
    CHECK(only.entropy == 0.0 && only.normalized_entropy == 1.0);
    CHECK(only.normalized_perplexity == 1.0 && only.effective_experts == 1.0);
    CHECK(only.cv == 0.0 && only.gini == 0.0 && !only.zipf);
    CHECK(only.collapsed && only.dead_count == 0);
}
