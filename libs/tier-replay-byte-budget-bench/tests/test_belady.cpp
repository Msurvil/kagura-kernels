#include "tier_replay/cache.hpp"
#include <cassert>

using namespace tier_replay;

int main() {
    const Trace trace{{1, 1, 1.0}, {2, 1, 1.0}, {3, 1, 1.0}, {1, 1, 1.0}, {2, 1, 1.0}, {3, 1, 1.0}};
    BeladyMIN standard(2, trace, BeladyMode::FarthestNextUse);
    const auto standard_result = replay(standard, trace);
    assert(standard_result.metrics.hits == 2);
    BeladyMIN normalized(2, trace, BeladyMode::ByteNormalized);
    const auto normalized_result = replay(normalized, trace);
    assert(normalized_result.metrics.hits == 2);

    const Trace weighted{{1, 8, 1.0}, {2, 2, 1.0}, {3, 2, 1.0}, {1, 8, 1.0}};
    BeladyMIN variable(10, weighted);
    const auto variable_result = replay(variable, weighted, {}, true);
    for (const auto used : variable_result.used_bytes_after_step) assert(used <= 10);
    assert(variable_result.metrics.hits == 1);
    return 0;
}
