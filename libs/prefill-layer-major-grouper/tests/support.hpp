#pragma once

#include "prefill/grouper.hpp"

#include <bit>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace test {

[[noreturn]] inline void fail(const char* condition, const char* file, int line) {
    std::fprintf(stderr, "%s(%d) failed check %s\n", file, line, condition);
    std::abort();
}

} // namespace test

// Keep all checks active in optimized builds.
#define CHECK(expr) do { if (!(expr)) ::test::fail(#expr, __FILE__, __LINE__); } while (false)

namespace test {

struct Fixture {
    prefill::Shape shape;
    std::vector<std::uint16_t> ids;
    std::vector<float> weights;
    std::vector<std::uint32_t> offsets;
    std::vector<std::uint16_t> active;
    std::vector<std::uint16_t> tokens;
    std::vector<float> gates;
    std::vector<std::uint8_t> ranks;

    explicit Fixture(prefill::Shape s)
        : shape(s), ids(s.routes()), weights(s.routes(), 1.0f), offsets(s.experts + 1),
          active(s.experts), tokens(s.routes()), gates(s.routes()), ranks(s.routes()) {}

    prefill::BucketStorage storage() {
        return {offsets, active, tokens, gates, ranks};
    }

    prefill::Buckets run() {
        const auto result = prefill::group(shape, ids, weights, this->storage());
        CHECK(result.status == prefill::Status::ok);
        return result.buckets;
    }
};

inline std::uint32_t bits(float x) {
    return std::bit_cast<std::uint32_t>(x);
}

inline void verify_group(const Fixture& f, const prefill::Buckets& b) {
    const auto n = f.shape.routes();
    CHECK(b.expert_offsets.size() == f.shape.experts + 1);
    CHECK(b.expert_offsets[0] == 0 && b.expert_offsets.back() == n);
    CHECK(b.token_indices.size() == n && b.gate_weights.size() == n && b.slot_ranks.size() == n);
    std::vector<unsigned char> seen(n);
    std::size_t active = 0;
    std::size_t total = 0;
    for (std::size_t e = 0; e < f.shape.experts; ++e) {
        const auto start = b.expert_offsets[e];
        const auto end = b.expert_offsets[e + 1];
        CHECK(start <= end && end <= n);
        total += b.bucket_len(e);
        if (start != end) {
            CHECK(active < b.active_experts.size() && b.active_experts[active] == e);
            ++active;
        }
        std::size_t prev = 0;
        for (auto p = start; p < end; ++p) {
            CHECK(b.token_indices[p] < f.shape.tokens && b.slot_ranks[p] < f.shape.top_k);
            const auto route = b.token_indices[p] * f.shape.top_k + b.slot_ranks[p];
            CHECK(p == start || route > prev);
            CHECK(seen[route] == 0 && f.ids[route] == e);
            CHECK(test::bits(f.weights[route]) == test::bits(b.gate_weights[p]));
            seen[route] = 1;
            prev = route;
        }
    }
    CHECK(active == b.active_experts.size());
    CHECK(total == n);
    for (const auto hit : seen) {
        CHECK(hit == 1);
    }
}

} // namespace test
