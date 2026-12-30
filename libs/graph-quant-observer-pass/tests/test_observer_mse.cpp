#include "graph_quant_observer/observer.hpp"

#include <array>
#include <cassert>
#include <cmath>

namespace test_observer_mse {

float absolute(float value) {
    return std::fabs(value);
}

}  // namespace test_observer_mse

int main() {
    using namespace graph_quant_observer;
    ObserverConfig minmax_config;
    minmax_config.kind = ObserverKind::MinMax;
    ObserverConfig mse_config;
    mse_config.kind = ObserverKind::Mse;
    mse_config.reservoir_capacity = 64;
    mse_config.mse_candidates = 24;
    const std::array<float, 9> values{-1.0F, -0.75F, -0.5F, -0.1F, 0.0F,
                                      0.2F, 0.4F, 0.7F, 20.0F};
    auto minmax = make_observer(minmax_config);
    auto mse = make_observer(mse_config);
    minmax->observe(values);
    mse->observe(values);
    const QuantizationParams full = minmax->finalize();
    const QuantizationParams clipped = mse->finalize();
    assert(full.valid && clipped.valid);
    assert(clipped.mse >= 0.0F);
    assert(test_observer_mse::absolute(clipped.max_value) <=
           test_observer_mse::absolute(full.max_value));
    assert(clipped.scale > 0.0F);

    ObserverConfig asymmetric_config = mse_config;
    asymmetric_config.mode = QuantizationMode::Asymmetric;
    asymmetric_config.quant_min = 0;
    asymmetric_config.quant_max = 255;
    auto asymmetric = make_observer(asymmetric_config);
    asymmetric->observe(values);
    const QuantizationParams asymmetric_params = asymmetric->finalize();
    assert(asymmetric_params.valid);
    assert(asymmetric_params.zero_point >= 0 && asymmetric_params.zero_point <= 255);
    return 0;
}
