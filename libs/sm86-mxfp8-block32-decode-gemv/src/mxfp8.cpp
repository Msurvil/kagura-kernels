#include <mxfp8/mxfp8.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace mxfp8 {
namespace {

constexpr auto values = [] {
    std::array<float, 256> table{};
    for (unsigned i = 0; i < table.size(); ++i) {
        table[i] = decode_e4m3fn(static_cast<Byte>(i));
    }
    return table;
}();

void check_planes(std::size_t count, std::size_t codes, std::size_t scales) {
    if (count % block_size || codes != count || scales != count / block_size) {
        throw std::invalid_argument("expected 32 weights and one scale per block");
    }
}

template<int M>
void reference_rows(std::size_t n, std::size_t k, const Byte* codes, const Byte* scales,
                    const float* x, float* y, const float* residual) {
    for (std::size_t row = 0; row < n; ++row) {
        float sums[M]{};
        for (std::size_t base = 0; base < k; base += block_size) {
            const float scale = decode_e8m0(*scales++);
            for (int i = 0; i < block_size; ++i) {
                const float w = values[*codes++] * scale;
                for (int t = 0; t < M; ++t) sums[t] += w * x[t * k + base + i];
            }
        }
        for (int t = 0; t < M; ++t) {
            const auto index = t * n + row;
            y[index] = residual ? sums[t] + residual[index] : sums[t];
        }
    }
}

} // namespace

void quantize(std::span<const float> weights, std::span<Byte> e4m3, std::span<Byte> e8m0) {
    check_planes(weights.size(), e4m3.size(), e8m0.size());
    for (std::size_t b = 0; b < e8m0.size(); ++b) {
        const auto block = weights.subspan(b * block_size, block_size);
        float peak = 0.0f;
        for (const float w : block) {
            if (!std::isfinite(w)) {
                peak = std::numeric_limits<float>::infinity();
                break;
            }
            peak = std::max(peak, std::abs(w));
        }
        // OCP MX shared exponent = floor(log2(amax)) - floor(log2(448)).
        const int exponent = encode_e8m0(peak);
        const auto code = static_cast<Byte>(exponent == 255 ? 255 : std::max(0, exponent - 8));
        e8m0[b] = code;
        const float scale = decode_e8m0(code);
        for (int i = 0; i < block_size; ++i) {
            e4m3[b * block_size + i] = code == 255 ? Byte{0x7f} : encode_e4m3fn(block[i] / scale);
        }
    }
}

void dequantize(std::span<const Byte> e4m3, std::span<const Byte> e8m0,
                std::span<float> weights) {
    check_planes(weights.size(), e4m3.size(), e8m0.size());
    for (std::size_t b = 0; b < e8m0.size(); ++b) {
        const float scale = decode_e8m0(e8m0[b]);
        for (int i = 0; i < block_size; ++i) {
            const auto index = b * block_size + i;
            weights[index] = values[e4m3[index]] * scale;
        }
    }
}

void gemv_reference(Shape s, std::span<const Byte> e4m3, std::span<const Byte> e8m0,
                    std::span<const float> x, std::span<float> y,
                    std::span<const float> residual) {
    if (!s.valid()) throw std::invalid_argument("invalid GEMV shape");
    check_planes(static_cast<std::size_t>(s.n) * s.k, e4m3.size(), e8m0.size());
    const auto m = static_cast<std::size_t>(s.m);
    if (x.size() != m * s.k || y.size() != m * s.n ||
        (!residual.empty() && residual.size() != y.size())) {
        throw std::invalid_argument("invalid input, output or residual extent");
    }
    const auto run = [&]<int M>() {
        reference_rows<M>(s.n, s.k, e4m3.data(), e8m0.data(), x.data(), y.data(),
                          residual.empty() ? nullptr : residual.data());
    };
    switch (s.m) {
        case 1: return run.operator()<1>();
        case 2: return run.operator()<2>();
        case 4: return run.operator()<4>();
        case 5: return run.operator()<5>();
        case 8: return run.operator()<8>();
    }
}

} // namespace mxfp8
