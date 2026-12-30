#include "graph_quant_observer/observer.hpp"

#include <array>
#include <cassert>

namespace test_observer_percentile {

bool between(float value, float low, float high) {
    return value >= low && value <= high;
}

}  // namespace test_observer_percentile

int main() {
    using namespace graph_quant_observer;
    ObserverConfig config;
    config.kind = ObserverKind::Percentile;
    config.percentile = 0.60F;
    config.reservoir_capacity = 32;
    config.seed = 42;
    auto observer = make_observer(config);
    const std::array<float, 7> values{-100.0F, -2.0F, -1.0F, 0.0F, 1.0F, 2.0F, 100.0F};
    observer->observe(values);
    const QuantizationParams params = observer->finalize();
    assert(params.valid);
    assert(params.sample_count == values.size());
    assert(params.max_value < 10.0F);
    assert(params.max_value > 1.0F);
    assert(test_observer_percentile::between(params.min_value, -10.0F, -1.0F));
    return 0;
}
