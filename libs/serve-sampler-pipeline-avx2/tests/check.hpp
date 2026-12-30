#pragma once

#include <serve_sampler/sampler.hpp>

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace test {

inline void require(bool ok, const char* expression, const char* file, int line) {
    if (!ok) {
        std::fprintf(stderr, "%s:%d failed: %s\n", file, line, expression);
        std::abort();
    }
}

#define CHECK(expr) ::test::require(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

inline constexpr float masked = std::bit_cast<float>(std::uint32_t{0xff800000u});

template<class Function>
void each_mode(Function run) {
    using namespace serve_sampler;
    run(Backend::scalar, Math::exact);
    if (serve_sampler::avx2_available()) {
        run(Backend::avx2, Math::exact);
        run(Backend::avx2, Math::fast);
    }
}

inline void simplex(std::span<const serve_sampler::Candidate> probabilities,
                    serve_sampler::Sample result, std::size_t vocab) {
    using namespace serve_sampler;
    CHECK(result.status == Status::ok);
    CHECK(!probabilities.empty());
    CHECK(result.token < vocab);
    std::vector<bool> seen(vocab);
    long double sum = 0;
    long double correction = 0;
    for (const auto& entry : probabilities) {
        CHECK(entry.id < vocab);
        CHECK(!seen[entry.id]);
        seen[entry.id] = true;
        CHECK(entry.probability > 0 && entry.probability <= 1);
        const auto next = sum + entry.probability;
        if (sum >= entry.probability) {
            correction += (sum - next) + entry.probability;
        } else {
            correction += (entry.probability - next) + sum;
        }
        sum = next;
    }
    CHECK(seen[result.token]);
    CHECK(std::abs((sum + correction) - 1.0L) <= 5e-16L);
}

inline void identical(std::span<const serve_sampler::Candidate> a,
                      std::span<const serve_sampler::Candidate> b) {
    CHECK(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        CHECK(a[i].id == b[i].id);
        CHECK(std::bit_cast<std::uint64_t>(a[i].probability) ==
              std::bit_cast<std::uint64_t>(b[i].probability));
    }
}

} // namespace test
