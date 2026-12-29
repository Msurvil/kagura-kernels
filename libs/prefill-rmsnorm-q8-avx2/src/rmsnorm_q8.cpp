#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace rmsnorm_q8 {
namespace {

bool detect_avx2() noexcept {
#if defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuidex(regs, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
    if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

Status validate(Shape shape, std::size_t inputs, std::size_t weights, std::size_t blocks) noexcept {
    const auto [rows, width, epsilon] = shape;
    if (rows == 0 || rows > max_rows || width == 0 || width % block_size != 0 ||
        width > std::numeric_limits<std::size_t>::max() / rows) {
        return Status::invalid_shape;
    }
    if (!std::isfinite(epsilon) || epsilon < 0) {
        return Status::invalid_epsilon;
    }
    if (inputs < rows * width || weights < width || blocks < rows * (width / block_size)) {
        return Status::buffer_too_small;
    }
    return Status::ok;
}

double widen(float x) noexcept { return x; }
double widen(BFloat16 x) noexcept { return x.to_float(); }

template<class Input>
Status scalar(Shape shape, std::span<const Input> x, std::span<const float> gamma,
              std::span<Block> output) noexcept {
    const auto status = validate(shape, x.size(), gamma.size(), output.size());
    if (status != Status::ok) {
        return status;
    }

    constexpr double limit = std::numeric_limits<float>::max();
    const auto [rows, width, epsilon] = shape;
    for (std::size_t row = 0; row < rows; ++row) {
        const auto* input = x.data() + row * width;
        double squares = 0;
        for (std::size_t i = 0; i < width; ++i) {
            const double v = widen(input[i]);
            squares += v * v;
        }
        const double ms = squares / static_cast<double>(width) + epsilon;
        const double inv = ms == 0 ? 0 : 1.0 / std::sqrt(ms);

        for (std::size_t base = 0; base < width; base += block_size) {
            float y[block_size];
            float peak = 0;
            for (std::size_t j = 0; j < block_size; ++j) {
                const double value = widen(input[base + j]) * inv * gamma[base + j];
                y[j] = static_cast<float>(std::clamp(value, -limit, limit));
                peak = std::max(peak, std::abs(y[j]));
            }

            Block& block = output[(row * width + base) / block_size];
            if (peak == 0) {
                block = {};
                continue;
            }
            block.scale = std::max(peak / 127.0f, std::numeric_limits<float>::denorm_min());
            block.sum = 0;
            for (std::size_t j = 0; j < block_size; ++j) {
                const float code = std::nearbyint(y[j] / block.scale);
                block.q[j] = static_cast<std::int8_t>(std::clamp(code, -127.0f, 127.0f));
                block.sum += block.q[j];
            }
        }
    }
    return Status::ok;
}

template<bool Fused, class Input>
Status dispatch(Shape shape, std::span<const Input> x, std::span<const float> gamma,
                std::span<Block> output, std::span<float> workspace = {}) noexcept {
    const auto status = validate(shape, x.size(), gamma.size(), output.size());
    if (status != Status::ok) {
        return status;
    }
    if (!Fused && workspace.size() < shape.rows * shape.width) {
        return Status::buffer_too_small;
    }
    if (!avx2_available()) {
        return Status::unsupported_cpu;
    }
    if constexpr (Fused) {
        detail::run_fused(shape, x.data(), gamma.data(), output.data());
    } else {
        detail::run_unfused(shape, x.data(), gamma.data(), output.data(), workspace.data());
    }
    return Status::ok;
}

} // namespace

bool avx2_available() noexcept {
    static const bool supported = detect_avx2();
    return supported;
}

Status reference(Shape s, std::span<const float> x, std::span<const float> gamma,
                 std::span<Block> output) noexcept {
    return scalar(s, x, gamma, output);
}

Status reference(Shape s, std::span<const BFloat16> x, std::span<const float> gamma,
                 std::span<Block> output) noexcept {
    return scalar(s, x, gamma, output);
}

Status fused_avx2(Shape s, std::span<const float> x, std::span<const float> gamma,
                  std::span<Block> output) noexcept {
    return dispatch<true>(s, x, gamma, output);
}

Status fused_avx2(Shape s, std::span<const BFloat16> x, std::span<const float> gamma,
                  std::span<Block> output) noexcept {
    return dispatch<true>(s, x, gamma, output);
}

Status unfused_avx2(Shape s, std::span<const float> x, std::span<const float> gamma,
                    std::span<Block> output, std::span<float> workspace) noexcept {
    return dispatch<false>(s, x, gamma, output, workspace);
}

Status unfused_avx2(Shape s, std::span<const BFloat16> x, std::span<const float> gamma,
                    std::span<Block> output, std::span<float> workspace) noexcept {
    return dispatch<false>(s, x, gamma, output, workspace);
}

} // namespace rmsnorm_q8
