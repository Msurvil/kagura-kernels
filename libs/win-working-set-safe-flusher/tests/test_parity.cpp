#include "check.hpp"
#include "wsf/simulator.hpp"

#include <array>
#include <random>
#include <vector>

using namespace wsf;

namespace {
// Scalar oracle, with one flag per page and no coalescing of repeated releases.
struct Reference {
    std::array<std::array<bool, 64>, 4> resident{};
    ResidencyStats stats{};

    Reference() {
        for (auto& pool : resident) {
            pool.fill(true);
        }
    }

    void step(std::size_t pool, std::uint64_t mask, bool purge) {
        for (auto& page : resident[pool]) {
            if (purge && page) {
                page = false;
                ++stats.pages_evicted;
            }
            if (mask & 1) {
                if (pool == 1) {
                    ++stats.tier2_accesses;
                    stats.tier2_hits += page;
                }
                stats.soft_faults += !page;
                page = true;
            }
            mask >>= 1;
        }
    }

    void check(const ResidencyStats& actual) const {
        CHECK(actual.pages_evicted == stats.pages_evicted);
        CHECK(actual.soft_faults == stats.soft_faults);
        CHECK(actual.tier2_hits == stats.tier2_hits);
        CHECK(actual.tier2_accesses == stats.tier2_accesses);
    }
};
} // namespace

int main() {
    std::minstd_rand random(32477);
    const auto mask = [&]() {
        return (std::uint64_t{1} << (random() % 64)) | (std::uint64_t{1} << (random() % 64));
    };
    std::vector<SimulationStep> trace;
    Reference global;
    Reference targeted;
    std::uint64_t scans = 0;
    std::array<std::uint64_t, 4> last{};
    for (std::uint64_t epoch = 0; epoch < 4096; ++epoch) {
        const std::uint64_t free_bytes = (random() % 3) * 150;
        const std::array access{mask(), mask(), random() % 7 ? std::uint64_t{0} : mask(),
                               random() % 11 ? std::uint64_t{0} : mask()};
        trace.push_back({epoch, free_bytes, access[0], access[1], access[2], access[3]});
        const bool scan = free_bytes < 200;
        scans += scan;
        for (std::size_t i = 0; i < access.size(); ++i) {
            global.step(i, access[i], scan);
            targeted.step(i, access[i], i >= 2 && free_bytes < 100 && epoch - last[i] >= 4);
            if (access[i]) {
                last[i] = epoch;
            }
        }
    }
    for (int run = 0; run < 2; ++run) {
        const auto result = simulate(trace, {100, 200, 300, 4, 0});
        CHECK(result.scans == scans);
        global.check(result.global);
        targeted.check(result.targeted);
    }
}
