#include "tier_replay/workload.hpp"
#include <cassert>

using namespace tier_replay;

int main() {
    for (const auto& workload : deterministic_workloads(500, 40, 99)) {
        assert(workload.trace.size() == 500);
        for (const auto& request : workload.trace) {
            assert(request.bytes > 0);
            assert(request.weight > 0.0);
        }
    }
    assert(zipfian_stationary(0, 10).empty());
    assert(phase_shift_drifting(20, 0).empty());
    return 0;
}
