// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#include "iq1s_moe/moe.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <iomanip>
#include <iostream>
#include <span>
#include <sstream>
#include <utility>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace iq1s_moe;

struct Options {
    std::vector<std::size_t> threads{1U, 2U, 4U};
    std::vector<std::size_t> tokens{1U, 4U, 5U};
    std::size_t cold_sets = 1U;
    std::size_t iterations = 1U;
};

[[nodiscard]] std::vector<float> fixture(std::size_t count, float phase) {
    std::vector<float> values(count);
    for (std::size_t index = 0; index < count; ++index) {
        values[index] = 0.2F * std::sin(phase + static_cast<float>(index) * 0.013F) +
                        0.05F * std::cos(static_cast<float>(index % 97U));
    }
    return values;
}

[[nodiscard]] std::size_t parse_count(std::string_view text) {
    std::size_t value = 0;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value == 0U) {
        throw std::invalid_argument("expected a positive integer");
    }
    return value;
}

void parse_list(std::string_view text, std::vector<std::size_t> &destination) {
    destination.clear();
    std::stringstream stream{std::string(text)};
    std::string item;
    while (std::getline(stream, item, ',')) {
        destination.push_back(parse_count(item));
    }
    if (destination.empty()) throw std::invalid_argument("empty list argument");
}

[[nodiscard]] Options parse_options(int argc, char **argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        if (argument == "--help") {
            std::cout << "usage: iq1s_moe_bench [--threads 1,2,4] [--M 1,4,5] "
                         "[--cold-sets 8] [--iterations N]\n";
            std::exit(0);
        }
        if (index + 1 >= argc) throw std::invalid_argument("missing option value");
        const std::string_view value(argv[++index]);
        if (argument == "--threads") parse_list(value, options.threads);
        else if (argument == "--M") parse_list(value, options.tokens);
        else if (argument == "--cold-sets") options.cold_sets = parse_count(value);
        else if (argument == "--iterations") options.iterations = parse_count(value);
        else throw std::invalid_argument("unknown option");
    }
    for (const std::size_t value : options.tokens) if (value < 1U || value > 5U) throw std::invalid_argument("M must be 1..5");
    for (const std::size_t value : options.threads) if (value < 1U || value > 32U) throw std::invalid_argument("threads must be 1..32");
    options.iterations = std::max(options.iterations, options.cold_sets);
    return options;
}

[[nodiscard]] MoeModel make_template_model() {
    constexpr std::size_t hidden = 7168;
    constexpr std::size_t intermediate = 1536;
    constexpr std::size_t experts = 8;
    MoeModel model(hidden, intermediate, experts);
    ExpertWeights base(hidden, intermediate);
    auto values = fixture(hidden * intermediate, 0.1F);
    base.gate.quantize(values);
    values = fixture(hidden * intermediate, 0.5F);
    base.up.quantize(values);
    values = fixture(hidden * intermediate, 0.9F);
    base.down.quantize(values);
    for (std::size_t expert = 0; expert < experts; ++expert) model.expert(expert) = base;
    return model;
}

[[nodiscard]] std::vector<MoeModel> make_weight_sets(std::size_t count) {
    std::vector<MoeModel> models;
    models.reserve(count);
    models.push_back(make_template_model());
    for (std::size_t index = 1; index < count; ++index) models.push_back(models.front());
    return models;
}

[[nodiscard]] std::vector<Route> make_routes(std::size_t tokens) {
    std::vector<Route> routes(tokens);
    for (Route &route : routes) {
        route.count = 8;
        for (std::size_t choice = 0; choice < 8U; ++choice) {
            route.expert[choice] = static_cast<std::uint32_t>(choice);
            route.weight[choice] = 0.125F;
        }
    }
    return routes;
}

struct Measurement {
    double total_ms;
    std::vector<float> output;
};

[[nodiscard]] Measurement measure(std::span<const MoeModel> models, std::size_t tokens,
                                  std::size_t threads, std::size_t iterations, bool reference) {
    const std::size_t hidden = models.front().hidden_size();
    const std::vector<float> input = fixture(tokens * hidden, 0.25F);
    const std::vector<Route> routes = make_routes(tokens);
    std::vector<float> output(tokens * hidden);
    MoeWorkspace workspace(tokens, hidden, models.front().intermediate_size(), threads);
    const auto forward = reference ? reference_moe_forward : gated_mlp_forward;
    const auto run = [&](const MoeModel &model) {
        if (!forward(model, input, tokens, routes, output, workspace)) {
            throw std::runtime_error("forward rejected benchmark input");
        }
    };
    // Warm the pool and code. For rotation the first timed set differs from this one.
    run(models.back());
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
        run(models[iteration % models.size()]);
    }
    const auto stop = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double, std::milli>(stop - start).count();
    return {elapsed / static_cast<double>(iterations), std::move(output)};
}

void report(std::string_view path, std::size_t threads, std::size_t tokens,
            std::string_view cache, std::size_t bytes_per_expert,
            const Measurement &measured, const Measurement &scalar) {
    double checksum = 0.0;
    double min_cosine = 1.0;
    const std::size_t hidden = measured.output.size() / tokens;
    for (std::size_t token = 0; token < tokens; ++token) {
        double xx = 0.0, yy = 0.0, xy = 0.0;
        for (std::size_t i = token * hidden; i < (token + 1U) * hidden; ++i) {
            const double x = measured.output[i];
            const double y = scalar.output[i];
            checksum += x;
            xx += x * x;
            yy += y * y;
            xy += x * y;
        }
        const double cosine = xy / std::sqrt(xx * yy);
        if (!(cosine >= 0.9995)) throw std::runtime_error("per-token cosine below 0.9995");
        min_cosine = std::min(min_cosine, cosine);
    }
    const double pairs = static_cast<double>(kMaxTopK * tokens);
    const double bandwidth = static_cast<double>(bytes_per_expert) * pairs / (measured.total_ms * 1.0e6);
    std::cout << path << ',' << threads << ',' << tokens << ',' << cache << ','
              << std::setprecision(9) << measured.total_ms / pairs << ',' << measured.total_ms
              << ',' << bandwidth << ',' << checksum << ',' << std::setprecision(12) << min_cosine
              << '\n' << std::flush;
}

} // namespace

int main(int argc, char **argv) {
    try {
        const Options options = parse_options(argc, argv);
        const auto models = make_weight_sets(options.cold_sets);
        const auto warm = std::span<const MoeModel>(models).first(1);
        const auto &expert = models.front().expert(0);
        const std::size_t bytes_per_expert =
            (expert.gate.blocks().size() + expert.up.blocks().size() + expert.down.blocks().size()) *
            sizeof(IQ1SBlock);
        std::cerr << "simd_path="
                  << (selected_simd_path() == SimdPath::AvxVnni ? "AVX-VNNI" :
                      selected_simd_path() == SimdPath::Avx2Fma ? "AVX2+FMA" : "scalar")
                  << " hidden=" << models.front().hidden_size()
                  << " intermediate=" << models.front().intermediate_size()
                  << " top_k=" << kMaxTopK << " bytes_per_expert=" << bytes_per_expert
                  << " iterations=" << options.iterations << " sets=" << models.size() << '\n';
        std::cout << "path,threads,M,cache,ms_per_expert,total_ms,GB_per_s,checksum,min_cosine\n";
        for (const std::size_t tokens : options.tokens) {
            const Measurement scalar = measure(warm, tokens, 1U, options.iterations, true);
            report("scalar", 1U, tokens, "warm", bytes_per_expert, scalar, scalar);
            for (const std::size_t threads : options.threads) {
                report("avx-auto", threads, tokens, "warm", bytes_per_expert,
                       measure(warm, tokens, threads, options.iterations, false), scalar);
                if (models.size() > 1U) {
                    report("avx-auto", threads, tokens, "cold-" + std::to_string(models.size()),
                           bytes_per_expert, measure(models, tokens, threads, options.iterations, false), scalar);
                }
            }
        }
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "benchmark error: " << error.what() << '\n';
        return 2;
    }
}
