#include "../support/data.hpp"
#include "parity.hpp"

#include <array>
#include <cmath>
#include <vector>

namespace {

using namespace sm86_lora;

// Model the lane-zero result of the CUDA reduction tree on a CPU-only host.
float tree(float* lanes, int width) {
    for (int stride = width / 2; stride > 0; stride /= 2)
        for (int i = 0; i < stride; ++i) lanes[i] += lanes[i + stride];
    return lanes[0];
}

template<class Weight>
float block_dot(const float* x, Weight weight) {
    std::array<float, 256> lanes{};
    for (int k = 0; k < K; ++k)
        lanes[k % 256] = std::fma(x[k], weight(k), lanes[k % 256]);
    std::array<float, 8> partial{};
    for (int w = 0; w < 8; ++w)
        partial[w] = tree(lanes.data() + 32 * w, 32);
    return tree(partial.data(), 8);
}

} // namespace

int main() {
    sample::Problem host;
    const Layer layer = host.layer(max_batch);
    std::vector<float> base(max_batch * N), projected(max_batch * max_rank);
    for (int m = 0; m < max_batch; ++m) {
        const float* x = layer.x + m * K;
        for (int n = 0; n < N; ++n) {
            base[m * N + n] = block_dot(x, [&](int k) {
                return decode_e4m3(layer.weights[n * K + k]) *
                       decode_e8m0(layer.scales[(n * K + k) / 32]);
            });
        }
        for (int r = 0; r < max_rank; ++r) {
            projected[m * max_rank + r] = block_dot(x, [&](int k) {
                return host.a[r * K + k];
            });
        }
    }
    if (!reference(layer)) return 1;
    test::compare(base, host.y, max_batch, 0);
    for (int rank : sample::ranks) {
        auto result = base;
        const auto adapter = host.adapter(rank, -0.75f);
        for (int m = 0; m < max_batch; ++m) {
            for (int n = 0; n < N; ++n) {
                std::array<float, 32> lanes{};
                for (int r = 0; r < rank; ++r) {
                    lanes[r % 32] = std::fma(projected[m * max_rank + r],
                                             adapter.b[n * rank + r], lanes[r % 32]);
                }
                float& y = result[m * N + n];
                y = std::fma(adapter.scale, tree(lanes.data(), 32), y);
            }
        }
        if (!reference(layer, adapter)) return 1;
        test::compare(result, host.y, max_batch, rank);
    }
}
