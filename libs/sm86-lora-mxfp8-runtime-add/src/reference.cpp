#include "sm86_lora/runtime.hpp"

#include <array>

namespace sm86_lora {
namespace {

constexpr auto values = [] {
    std::array<float, 256> table{};
    for (unsigned i = 0; i < table.size(); ++i)
        table[i] = decode_e4m3(static_cast<std::uint8_t>(i));
    return table;
}();

template<int M>
void evaluate(Layer layer, Adapter adapter) noexcept {
    // Compute the projection only once per input. Never materialize W + B*A.
    const int rank = adapter.scale == 0.0f ? 0 : adapter.rank;
    float projected[M][max_rank];
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < rank; ++r) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k)
                sum += layer.x[m * K + k] * adapter.a[r * K + k];
            projected[m][r] = sum;
        }
    }

    for (int n = 0; n < N; ++n) {
        float base[M]{};
        for (int g = 0; g < blocks_per_row; ++g) {
            const float scale = decode_e8m0(layer.scales[n * blocks_per_row + g]);
            for (int i = 0; i < block_size; ++i) {
                const int k = g * block_size + i;
                const float w = values[layer.weights[n * K + k]] * scale;
                for (int m = 0; m < M; ++m)
                    base[m] += layer.x[m * K + k] * w;
            }
        }
        for (int m = 0; m < M; ++m) {
            float result = base[m];
            if (rank) {
                float delta = 0.0f;
                for (int r = 0; r < rank; ++r)
                    delta += projected[m][r] * adapter.b[n * rank + r];
                result += adapter.scale * delta;
            }
            layer.y[m * N + n] = result;
        }
    }
}

} // namespace

bool reference(Layer layer, Adapter adapter) noexcept {
    if (!valid(layer) || !valid(adapter)) return false;
    switch (layer.m) {
    case 1: evaluate<1>(layer, adapter); break;
    case 2: evaluate<2>(layer, adapter); break;
    case 3: evaluate<3>(layer, adapter); break;
    case 4: evaluate<4>(layer, adapter); break;
    case 5: evaluate<5>(layer, adapter); break;
    case 6: evaluate<6>(layer, adapter); break;
    case 7: evaluate<7>(layer, adapter); break;
    case 8: evaluate<8>(layer, adapter); break;
    }
    return true;
}

} // namespace sm86_lora
