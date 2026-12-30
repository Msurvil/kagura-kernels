#include <symshape/shape.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <random>

namespace {

constexpr unsigned seed = 20261229;
constexpr int passes = 256;
using Inputs = std::array<symshape::Bindings, 4096>;

template<class Operation>
bool measure(const char* name, const Inputs& inputs, Operation op, symshape::Int expected) {
    using Clock = std::chrono::steady_clock;
    const double operations = static_cast<double>(passes * inputs.size());
    std::array<double, 7> times{};
    symshape::Int checksum = 0;
    for (double& time : times) {
        checksum = 0;
        const auto start = Clock::now();
        for (int pass = 0; pass < passes; ++pass)
            for (const auto& values : inputs) checksum += op(values);
        const auto elapsed = Clock::now() - start;
        if (checksum != passes * expected) return false;
        time = std::chrono::duration<double, std::nano>(elapsed).count() / operations;
    }
    std::sort(times.begin(), times.end());
    const double median = times[times.size() / 2];
    std::printf("%-18s %8.2f ns/op  %8.2f Mops/s  checksum=%" PRId64 "\n",
                name, median, 1000.0 / median, checksum);
    return true;
}

} // namespace

int main() {
    using namespace symshape;
    std::mt19937 rng{seed};
    Inputs inputs{};
    const Dim expr = 3 * B + 2 * S - H + 64;
    const Dim lhs[]{B, 2 * S + 1, 1, H};
    const Dim rhs[]{1, S, 64};
    const auto plan = symshape::broadcast(lhs, rhs);
    if (!plan) return 1;
    const auto dimension = [&](Bindings v) {
        const auto result = expr.resolve(v);
        return result ? result.value : Int{-1};
    };
    const auto broadcast4 = [&](Bindings v) {
        const auto result = plan.value.resolve(v);
        if (!result) return Int{-1};
        const auto dims = result.value.extents();
        return dims[0] + dims[1] + dims[2] + dims[3];
    };
    Int dim_sum = 0, shape_sum = 0;
    for (auto& v : inputs) {
        v.b = 1 + rng() % 64;
        v.s = 1 + rng() % 4096;
        v.h = rng() % 2 ? 1 : 64;
        const Int expected_dim = 3 * v.b + 2 * v.s - v.h + 64;
        const Int expected_shape = v.b + 3 * v.s + 65;
        if (dimension(v) != expected_dim || broadcast4(v) != expected_shape) return 1;
        dim_sum += expected_dim;
        shape_sum += expected_shape;
    }
    std::printf("seed=%u  ops/sample=%zu  median of 7 samples\n", seed, passes * inputs.size());
    if (!measure("affine dimension", inputs, dimension, dim_sum) ||
        !measure("rank-4 broadcast", inputs, broadcast4, shape_sum)) return 1;
    return 0;
}
