#include <mxqkv/mxqkv.hpp>

#include <array>
#include <cmath>

namespace mxqkv {
namespace {

constexpr auto elements = [] {
    std::array<float, 256> table{};
    for (unsigned i = 0; i < table.size(); ++i) {
        table[i] = e4m3fn(static_cast<std::uint8_t>(i));
    }
    return table;
}();

} // namespace

float e8m0(std::uint8_t code) noexcept {
    return code == 255 ? std::numeric_limits<float>::quiet_NaN()
                       : std::ldexp(1.0f, static_cast<int>(code) - 127);
}

bool reference(const Gemv& problem) noexcept {
    if (!problem.valid()) {
        return false;
    }
    alignas(64) float weights[k];
    const auto project = [&](int start, int width, float* output) {
        for (int col = 0; col < width; ++col) {
            const int row = start + col;
            for (int block = 0; block < blocks_per_row; ++block) {
                const float scale = e8m0(problem.scales[row * blocks_per_row + block]);
                for (int i = 0; i < block_size; ++i) {
                    const int j = block * block_size + i;
                    weights[j] = elements[problem.values[row * k + j]] * scale;
                }
            }
            for (int token = 0; token < problem.m; ++token) {
                const float* input = problem.x.data() + token * k;
                float sum = 0.0f;
                for (int j = 0; j < k; ++j) {
                    sum += weights[j] * input[j];
                }
                output[token * width + col] = sum;
            }
        }
    };
    project(0, nq, problem.q.data());
    project(nq, nkv, problem.key.data());
    project(nq + nkv, nkv, problem.v.data());
    return true;
}

} // namespace mxqkv
