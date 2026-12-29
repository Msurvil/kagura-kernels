#pragma once

#include "token_pack/tensors.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

// Remain active under NDEBUG.
#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #__VA_ARGS__); \
    std::abort(); \
} } while (false)

template<class Error, class Operation>
void check_throws(Operation operation) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    CHECK(false);
}

namespace test {

using namespace token_pack;

inline constexpr Algorithm algorithms[] = {
    Algorithm::FirstFitDecreasing, Algorithm::BestFitDecreasing, Algorithm::NextFit
};
inline constexpr std::uint32_t contexts[] = {4096, 8192, 16384, 32768};

// Unique token values identify every source position, including token zero.
struct Dataset {
    std::vector<std::int32_t> ids;
    std::vector<std::uint8_t> masks;
    std::vector<Example> examples;

    explicit Dataset(const std::vector<std::uint32_t>& lengths) {
        for (auto length : lengths) {
            for (std::uint32_t i = 0; i < length; ++i) {
                ids.push_back(static_cast<std::int32_t>(ids.size()));
                masks.push_back(static_cast<std::uint8_t>(i % 5 >= 2));
            }
        }
        std::size_t start = 0;
        for (auto length : lengths) {
            examples.push_back({std::span(ids).subspan(start, length),
                                std::span(masks).subspan(start, length)});
            start += length;
        }
    }
};

} // namespace test
