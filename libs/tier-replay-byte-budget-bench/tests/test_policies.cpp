#include "tier_replay/cache.hpp"
#include <cassert>
#include <cstdint>
#include <random>
#include <memory>

using namespace tier_replay;

int main() {
    const Trace trace{{1, 4, 1.0}, {2, 6, 1.0}, {1, 4, 1.0}, {2, 6, 1.0}, {3, 5, 1.0}, {1, 4, 1.0}};
    for (auto* policy : std::vector<Policy*>{new LRU(10), new SLRU(10), new ARC(10), new WTinyLFU(10)}) {
        const auto result = replay(*policy, trace, {}, true);
        assert(result.used_bytes_after_step.size() == trace.size());
        for (const auto used : result.used_bytes_after_step) assert(used <= 10);
        delete policy;
    }
    LRU oversized(10);
    auto result = replay(oversized, Trace{{9, 11, 1.0}, {9, 11, 1.0}}, {}, true);
    assert(result.metrics.hits == 0 && result.metrics.fetched_bytes == 22);
    assert(oversized.used_bytes() == 0);

    std::mt19937 generator(321);
    Trace random_trace;
    for (std::size_t i = 0; i < 300; ++i) {
        random_trace.push_back({static_cast<std::uint32_t>(generator() % 24),
                                static_cast<std::uint64_t>(1 + generator() % 25), 1.0});
    }
    for (int mode = 0; mode < 6; ++mode) {
        std::unique_ptr<Policy> random_policy;
        if (mode == 0) random_policy = std::make_unique<LRU>(64);
        if (mode == 1) random_policy = std::make_unique<SLRU>(64);
        if (mode == 2) random_policy = std::make_unique<ARC>(64);
        if (mode == 3) random_policy = std::make_unique<WTinyLFU>(64);
        if (mode == 4) random_policy = std::make_unique<BeladyMIN>(64, random_trace, BeladyMode::FarthestNextUse);
        if (mode == 5) random_policy = std::make_unique<BeladyMIN>(64, random_trace, BeladyMode::ByteNormalized);
        const auto random_result = replay(*random_policy, random_trace, {}, true);
        for (const auto used : random_result.used_bytes_after_step) assert(used <= 64);
    }
    return 0;
}
