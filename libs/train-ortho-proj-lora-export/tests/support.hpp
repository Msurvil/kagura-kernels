#pragma once

#include "ortho_lora/gguf.hpp"

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace test {

inline void check(bool ok, const char* text, const char* file, int line) {
    if (!ok) {
        std::fprintf(stderr, "%s:%d: check failed: %s\n", file, line, text);
        std::abort();
    }
}

template<class Operation>
bool rejected(Operation operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (const std::overflow_error&) {
        return true;
    }
    return false;
}

inline bool identical(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

inline ortho_lora::Adapter example() {
    return {"llama", 1.5f, {{"blk.0.attn_q.weight", {3, 2, 2},
                             {1.f, -0.f, 0.5f, -2.f, 4.f, -8.f}, {1.25f, -0.25f, -1.f, 2.f}}}};
}

} // namespace test

#define CHECK(...) test::check(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__, __FILE__, __LINE__)
#define REJECT(...) CHECK(test::rejected([&] { (void)(__VA_ARGS__); }))
