// SPDX-License-Identifier: MIT
#include <tensor_shape_broadcast/tensor_layout.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {
using namespace tsb;
using Layouts = std::array<TensorLayout, 3>;
using Clock = std::chrono::steady_clock;

constexpr index_t width = sizeof(float);
constexpr std::size_t count = 32768;
std::array<float, count * 2> a{};
std::array<float, count> b{}, output{};
volatile double sink{};

template<class T>
T require(const Expected<T>& x) {
    if (!x) std::abort();
    return *x;
}

// Use the same runtime-rank loop nest for both plans. All operands in these
// examples have float-aligned offsets and strides.
void add(const Layouts& plan, std::size_t axis, const float* x, const float* y, float* z) {
    const auto n = plan[0].shape[axis];
    const auto sx = plan[0].strides[axis] / width;
    const auto sy = plan[1].strides[axis] / width;
    const auto sz = plan[2].strides[axis] / width;
    if (axis + 1 < plan[0].rank) {
        for (index_t i = 0; i < n; ++i)
            add(plan, axis + 1, x + i * sx, y + i * sy, z + i * sz);
    } else if (sx == 1 && sy == 1 && sz == 1) {
        for (index_t i = 0; i < n; ++i) z[i] = x[i] + y[i];
    } else {
        for (index_t i = 0; i < n; ++i) z[i * sz] = x[i * sx] + y[i * sy];
    }
}

void run_add(const Layouts& plan) {
    add(plan, 0, a.data() + plan[0].byte_offset / width,
        b.data() + plan[1].byte_offset / width, output.data() + plan[2].byte_offset / width);
}

template<class Work>
double median_ns(int iterations, Work work) {
    std::array<double, 7> samples{};
    sink = work(2);
    for (double& sample : samples) {
        const auto start = Clock::now();
        sink = work(iterations);
        const auto elapsed = Clock::now() - start;
        sample = std::chrono::duration<double, std::nano>(elapsed).count() / iterations;
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

double time_add(const Layouts& plan, std::size_t period) {
    output.fill(-1);
    run_add(plan);
    const auto first = static_cast<std::size_t>(plan[0].byte_offset / width);
    for (std::size_t i = 0; i < count; ++i) {
        if (output[i] != a[first + i] + b[i % period]) std::abort();
    }
    return median_ns(400, [&](int iterations) {
        double sum = 0;
        for (int i = 0; i < iterations; ++i) {
            run_add(plan);
            sum += output[static_cast<std::size_t>(i) % count];
        }
        return sum;
    });
}

void measure(Shape shape, const Shape& tail) {
    const auto z = require(make_contiguous(shape, width));
    if (require(z.numel()) != static_cast<index_t>(count)) std::abort();
    ++shape.dims[0];
    const auto x = require(require(make_contiguous(shape, width)).slice(0, 1));
    const auto y = require(make_contiguous(tail, width));
    const auto expanded = require(broadcast_layouts(x, y, z));
    const auto merged = require(coalesce_dims(expanded));
    const double plan_ns = median_ns(50000, [&](int iterations) {
        index_t sum = 0;
        auto view = x;
        for (int i = 0; i < iterations; ++i) {
            // Vary the input view so the planner must run on every iteration.
            view.byte_offset = x.byte_offset - (i % 16) * width;
            const auto broadcast = broadcast_layouts(view, y, z);
            if (!broadcast) std::abort();
            const auto plan = coalesce_dims(*broadcast);
            if (!plan) std::abort();
            sum += (*plan)[0].byte_offset + (*plan)[1].shape[0] + (*plan)[2].strides[0];
        }
        return static_cast<double>(sum);
    });
    const auto period = static_cast<std::size_t>(require(y.numel()));
    const double before = time_add(expanded, period);
    const double after = time_add(merged, period);
    std::printf("%zuD -> %zuD | broadcast + coalesce %.1f ns/op | "
                "add %.2f -> %.2f us | %.2fx speedup\n",
                x.rank, merged[0].rank, plan_ns, before / 1000, after / 1000, before / after);
}
} // namespace

int main() {
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = static_cast<float>(i % 101);
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = static_cast<float>(i % 47);
    std::puts("32768 float elements, median of 7 batches");
    measure({8, 8, 8, 16, 4}, {8, 16, 4});
    measure({4, 4, 8, 8, 16, 2}, {8, 16, 2});
}
