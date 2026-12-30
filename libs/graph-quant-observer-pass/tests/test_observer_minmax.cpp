#include "graph_quant_observer/observer.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <limits>

namespace test_observer_minmax {

bool nearly_equal(float left, float right, float tolerance) {
    return std::fabs(left - right) <= tolerance;
}

}  // namespace test_observer_minmax

int main() {
    using namespace graph_quant_observer;
    ObserverConfig config;
    config.kind = ObserverKind::MinMax;
    auto observer = make_observer(config);
    const std::array<float, 6> values{
        -2.0F, 0.5F, 3.0F, -1.0F,
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity()};
    observer->observe(values);
    const QuantizationParams params = observer->finalize();
    assert(params.valid);
    assert(params.sample_count == 4);
    assert(test_observer_minmax::nearly_equal(observer->observed_min(), -2.0F, 1.0e-6F));
    assert(test_observer_minmax::nearly_equal(observer->observed_max(), 3.0F, 1.0e-6F));
    assert(params.zero_point == 0);
    assert(params.scale > 0.0F);
    observer->reset();
    assert(observer->sample_count() == 0);
    assert(!observer->finalize().valid);
    return 0;
}
