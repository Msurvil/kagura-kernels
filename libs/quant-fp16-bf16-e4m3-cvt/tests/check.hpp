#pragma once

#include "fp_cvt/convert.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace test {

using fp_cvt::backend;
using fp_cvt::format;
using fp_cvt::storage_t;

inline void check(bool ok, const char* expression, const char* file, int line) {
    if (!ok) {
        std::fprintf(stderr, "%s(%d) failed %s\n", file, line, expression);
        std::abort();
    }
}

#define CHECK(...) ::test::check((__VA_ARGS__), #__VA_ARGS__, __FILE__, __LINE__)

template<class Fn>
void each_format(Fn fn) {
    fn.template operator()<format::fp32>();
    fn.template operator()<format::fp16>();
    fn.template operator()<format::bf16>();
    fn.template operator()<format::e4m3>();
    fn.template operator()<format::e5m2>();
}

template<class Fn>
void each_pair(Fn fn) {
    test::each_format([&]<format From> {
        test::each_format([&]<format To> {
            if constexpr (From != To) fn.template operator()<From, To>();
        });
    });
}

template<class T>
constexpr std::uint32_t bits(T value) noexcept {
    if constexpr (std::is_same_v<T, float>) return std::bit_cast<std::uint32_t>(value);
    else return value;
}

constexpr float as_float(std::uint32_t raw) noexcept {
    return std::bit_cast<float>(raw);
}

inline backend fast_path() noexcept {
    return fp_cvt::avx2_available() ? backend::avx2 : backend::automatic;
}

template<format From, format To>
void parity(const storage_t<From>* input, std::size_t count) {
    std::vector<storage_t<To>> scalar(count), fast(count);
    CHECK(fp_cvt::convert<To, From>(input, scalar.data(), count, backend::scalar));
    CHECK(fp_cvt::convert<To, From>(input, fast.data(), count, test::fast_path()));
    for (std::size_t i = 0; i < count; ++i) {
        const auto expected = test::bits(fp_cvt::convert_one<To, From>(input[i]));
        if (test::bits(scalar[i]) != expected || test::bits(fast[i]) != expected) {
            std::fprintf(stderr, "formats %u -> %u at %zu input %08x expected %08x scalar %08x fast %08x\n",
                         static_cast<unsigned>(From), static_cast<unsigned>(To), i,
                         test::bits(input[i]), expected, test::bits(scalar[i]), test::bits(fast[i]));
            std::abort();
        }
    }
}

template<format From>
void all_targets(const storage_t<From>* input, std::size_t count) {
    test::each_format([&]<format To> {
        if constexpr (From != To) test::parity<From, To>(input, count);
    });
}

} // namespace test
