// SPDX-License-Identifier: MIT
#include "moe_route/route.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using namespace moe_route;
using std::size_t;
constexpr size_t rows = 256;
constexpr size_t passes = 32;
constexpr TopK options{8, true, 1.0f};
constexpr Grouping grouping{8, 4, 2};

struct Data {
    std::vector<float> logits;
    std::vector<float> bias;
    std::array<Route, 32 * options.k> output{};
    std::array<float, 256> scratch{};
    std::array<GroupScore, grouping.n_group> groups{};

    explicit Data(size_t e) : logits(rows * e), bias(e) {
        std::mt19937 random(314);
        auto sample = [&] {
            return static_cast<float>(random() >> 8) / 8388608.0f - 1.0f;
        };
        for (auto& value : logits) value = 5.0f * sample();
        for (auto& value : bias) value = 0.1f * sample();
    }
};

double run(Data& data, size_t tokens, Backend backend, bool grouped, double& checksum) {
    const size_t batch_size = data.bias.size() * tokens;
    const Workspace work{data.scratch, data.groups};
    auto pass = [&] {
        for (size_t i = 0; i < data.logits.size(); i += batch_size) {
            const std::span<const float> x(data.logits.data() + i, batch_size);
            const Status status = grouped
                ? route_sigmoid_grouped_topk_batch(x, tokens, options, grouping, data.bias,
                                                  data.output, work, backend)
                : route_softmax_topk_batch(x, tokens, options, data.output, work, backend);
            if (status != Status::Ok) std::abort();
        }
    };

    using Clock = std::chrono::steady_clock;
    std::array<double, 7> samples{};
    pass();
    for (auto& ns : samples) {
        const auto start = Clock::now();
        for (size_t i = 0; i < passes; ++i) pass();
        const auto elapsed = Clock::now() - start;
        ns = std::chrono::duration<double, std::nano>(elapsed).count() / (passes * rows);
        for (const auto& route : std::span(data.output).first(tokens * options.k)) {
            checksum += static_cast<double>(route.expert_id) * route.weight;
        }
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}
} // namespace

int main() {
    double checksum = 0;
    std::puts("router    backend    E   M   ns/token   M tokens/s");
    for (size_t e : {64u, 128u, 256u}) {
        Data data(e);
        for (bool grouped : {false, true}) {
            for (size_t tokens : {1u, 4u, 8u, 32u}) {
                for (Backend backend : {Backend::Scalar, Backend::AVX2}) {
                    if (!backend_available(backend)) continue;
                    const double ns = run(data, tokens, backend, grouped, checksum);
                    std::printf("%-9s %-7s %4zu %3zu %10.1f %12.3f\n",
                                grouped ? "grouped" : "softmax",
                                backend == Backend::Scalar ? "Scalar" : "AVX2",
                                e, tokens, ns, 1000.0 / ns);
                }
            }
        }
    }
    std::printf("checksum %.8f\n", checksum);
}
