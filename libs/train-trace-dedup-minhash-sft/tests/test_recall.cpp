#include "check.hpp"
#include "../bench/synthetic.hpp"

using namespace trace_dedup;

int main() {
    for (auto bands : {32U, 16U, 1U}) {
        Config config;
        config.bands = bands;
        config.rows = num_hashes / bands;
        const auto q = synthetic::evaluate(32, config);
        CHECK(q.pairs == 8128 && q.positives >= 64);
        CHECK(q.missed == 0 && q.spurious == 0);
        CHECK(q.wrong_clusters == 0 && q.violations == 0);
        CHECK(q.lsh_matches + q.prefix_matches == q.positives);
        CHECK(q.precision() == 1);
        if (bands == 32) {
            CHECK(q.recall() >= 0.98);
            CHECK(q.lsh_candidates > q.lsh_matches);
        }
        if (bands == 1) CHECK(q.prefix_matches > 0);
    }
}
