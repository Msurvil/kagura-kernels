#include "../support/data.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {

using namespace sm86_lora;

double time_layer(Layer layer, Adapter adapter) {
    using clock = std::chrono::steady_clock;
    const auto start = clock::now();
    const bool ok = reference(layer, adapter);
    const auto end = clock::now();
    if (!ok || !std::isfinite(layer.y[layer.m * N - 1])) std::exit(EXIT_FAILURE);
    return std::chrono::duration<double, std::micro>(end - start).count();
}

constexpr int pairs = 15;
using Samples = std::array<double, pairs>;

double median(Samples values) {
    std::sort(values.begin(), values.end());
    return values[pairs / 2];
}

} // namespace

int main() {
    sample::Problem data;
    std::printf("CPU FP32 reference, %d alternating pairs, median us/layer\n", pairs);
    std::puts(" M   r      base_us   enabled_us  paired_delta_us    delta_MAD_us");
    for (int m : {1, max_batch}) {
        const auto layer = data.layer(m);
        for (int r : sample::ranks) {
            const auto adapter = data.adapter(r);
            time_layer(layer, {});
            time_layer(layer, adapter);
            Samples base{}, enabled{}, delta{};
            for (int i = 0; i < pairs; ++i) {
                if (i % 2) {
                    enabled[i] = time_layer(layer, adapter);
                    base[i] = time_layer(layer, {});
                } else {
                    base[i] = time_layer(layer, {});
                    enabled[i] = time_layer(layer, adapter);
                }
                delta[i] = enabled[i] - base[i];
            }
            const double overhead = median(delta);
            for (double& v : delta) v = std::abs(v - overhead);
            std::printf("%2d  %2d   %10.2f   %10.2f   %+12.2f   %12.2f\n",
                        m, r, median(base), median(enabled), overhead, median(delta));
        }
    }
}
