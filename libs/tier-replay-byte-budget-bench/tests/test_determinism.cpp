#include "tier_replay/workload.hpp"
#include "tier_replay/cache.hpp"
#include <cassert>

using namespace tier_replay;

int main() {
    const auto a = deterministic_workloads(1000, 80, 1234);
    const auto b = deterministic_workloads(1000, 80, 1234);
    assert(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        assert(a[i].name == b[i].name);
        assert(a[i].trace == b[i].trace);
    }
    LRU one(32'000'000), two(32'000'000);
    const auto first = replay(one, a[0].trace).metrics;
    const auto second = replay(two, b[0].trace).metrics;
    assert(first.hits == second.hits && first.fetched_bytes == second.fetched_bytes);
    return 0;
}
