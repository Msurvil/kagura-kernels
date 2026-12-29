#pragma once

#include <vnni_iq/gemv.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s:%d check failed: %s\n", __FILE__, __LINE__, #expr); \
    std::abort(); \
} } while (false)

namespace test {

struct Data {
    using Byte = std::uint8_t;
    vnni_iq::Format format;
    std::size_t rows, tokens, columns;
    std::vector<Byte> indices, weights, acts;
    std::vector<std::int32_t> result;

    Data(vnni_iq::Format f, std::size_t r, std::size_t m, std::size_t k)
        : format(f), rows(r), tokens(m), columns(k),
          indices(r * vnni_iq::layout(f, k).indices_per_row),
          weights(r * vnni_iq::layout(f, k).bytes_per_row), acts(m * k), result(r * m, -42) {
        std::uint32_t seed = 8743;
        auto next = [&] {
            seed = seed * 1664525u + 1013904223u;
            return static_cast<Byte>(seed >> 24);
        };
        for (auto& i : indices) i = next() % (f == vnni_iq::Format::iq2 ? 4 : 8);
        for (auto& a : acts) a = next();
        this->repack();
    }

    void repack() {
        CHECK(vnni_iq::pack(format, rows, columns, indices, weights) == vnni_iq::Status::ok);
    }

    vnni_iq::Problem problem() { return {rows, tokens, columns, weights, acts, result}; }

    std::vector<std::int32_t> reference() {
        CHECK(vnni_iq::gemv(format, this->problem(), vnni_iq::Backend::scalar) ==
              vnni_iq::Status::ok);
        auto copy = result;
        std::fill(result.begin(), result.end(), -42);
        return copy;
    }
};
} // namespace test
