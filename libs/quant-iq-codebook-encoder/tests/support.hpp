#pragma once

#include <iq/codec.hpp>
#include <iq/metrics.hpp>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

namespace test {

inline void require(bool ok, const char* expr, const char* file, int line) {
    if (!ok) {
        std::fprintf(stderr, "%s:%d check failed: %s\n", file, line, expr);
        std::abort();
    }
}

#define CHECK(expr) ::test::require(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

using samples = std::array<float, iq::block_size>;

struct random_stream {
    std::uint32_t state = 0x91a2b3c4u;

    std::uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }

    float centered() {
        return (static_cast<float>(this->next() & 1023) - 512.0f) / 512.0f;
    }

    samples signal() {
        samples x{};
        for (unsigned i = 0; i < x.size(); ++i) {
            const float scale = 0.125f * (1 + (i / iq::subblock_size) % 5);
            x[i] = (this->centered() + this->centered() + this->centered()) * scale;
        }
        return x;
    }
};

template<class Block>
inline double loss(const samples& x, unsigned iterations, std::span<const float> training,
                   std::span<const float> evaluation) {
    Block packed;
    test::samples decoded;
    CHECK(iq::encode(x, packed, training, {iterations}));
    CHECK(iq::decode(packed, decoded));
    const auto result = iq::evaluate(x, decoded, evaluation);
    CHECK(result.has_value());
    return result->mse;
}

} // namespace test
