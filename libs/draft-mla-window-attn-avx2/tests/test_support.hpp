#pragma once

#include "draft_mla/attention.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <source_location>
#include <vector>

namespace dm = draft_mla;

namespace tests {

inline void check(bool condition, const char* message,
                  std::source_location location = std::source_location::current()) {
    if (!condition) {
        std::fprintf(stderr, "%s(%u) %s\n", location.file_name(),
                     static_cast<unsigned>(location.line()), message);
        std::exit(EXIT_FAILURE);
    }
}

template<dm::KVElement T>
constexpr T encode(float value) {
    if constexpr (std::same_as<T, float>) {
        return value;
    } else {
        return T::from_float(value);
    }
}

struct Samples {
    std::uint32_t state;
    float next() {
        state = 1664525U * state + 1013904223U;
        return static_cast<float>(state >> 8) * 0x1p-23f - 1.0f;
    }
};

constexpr float poison = std::numeric_limits<float>::quiet_NaN();

template<dm::KVElement T>
struct Example {
    dm::Config c;
    std::vector<float> q;
    std::vector<T> k, v;
    std::vector<float> out;
    std::vector<double> gold;
    alignas(dm::scratch_alignment) std::array<float, 2 * dm::max_window + 8> work{};

    explicit Example(dm::Config config, std::uint32_t seed = 12345)
        : c(config), q(c.query_tokens * c.num_q_heads * c.head_dim),
          k(c.capacity * c.num_kv_heads * c.head_dim, tests::encode<T>(tests::poison)),
          v(k), out(q.size()), gold(q.size()) {
        Samples rng{seed};
        for (auto& value : q) {
            value = rng.next();
        }
        for (std::size_t h = 0; h < c.num_kv_heads; ++h) {
            for (std::size_t t = 0; t < c.window; ++t) {
                const auto slot = (c.first + t) % c.capacity;
                const auto offset = (h * c.capacity + slot) * c.head_dim;
                for (std::size_t j = 0; j < c.head_dim; ++j) {
                    k[offset + j] = tests::encode<T>(rng.next());
                    v[offset + j] = tests::encode<T>(rng.next());
                }
            }
        }
    }

    dm::KVCache<T> cache() const { return {k, v}; }

    std::span<float> scratch() {
        const auto count = dm::scratch_floats(c);
        tests::check(count > 0 && count <= 2 * dm::max_window, "unexpected workspace size");
        return std::span<float>(work).first(count);
    }

    void run(dm::ExpMode mode = dm::ExpMode::polynomial) {
        std::fill(out.begin(), out.end(), tests::poison);
        work.fill(tests::poison);
        auto space = this->scratch();
        const auto status = dm::attention_forward(c, q, this->cache(), out, space, mode);
        tests::check(status == dm::Status::ok, "forward failed");
        for (auto i = space.size(); i < work.size(); ++i) {
            tests::check(std::isnan(work[i]), "workspace overrun");
        }
    }

    double compare() {
        std::fill(gold.begin(), gold.end(), tests::poison);
        const auto status = dm::attention_reference(c, q, this->cache(), gold);
        tests::check(status == dm::Status::ok, "reference failed");
        double peak = 0;
        for (auto mode : {dm::ExpMode::standard, dm::ExpMode::polynomial}) {
            this->run(mode);
            for (std::size_t i = 0; i < gold.size(); ++i) {
                const double error = std::abs(out[i] - gold[i]);
                if (!(error <= 1e-5)) {
                    std::fprintf(stderr, "W=%zu first=%zu D=%zu i=%zu actual=%.9g expected=%.17g\n",
                                 c.window, c.first, c.head_dim, i, out[i], gold[i]);
                    tests::check(false, "absolute error exceeds 1e-5 or is nonfinite");
                }
                peak = std::max(peak, error);
            }
        }
        return peak;
    }
};

} // namespace tests
