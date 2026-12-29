#pragma once

#include <mxfp4/mxfp4.hpp>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>

namespace test {

[[noreturn]] inline void fail(const char* file, int line, const char* expression) {
    std::fprintf(stderr, "%s:%d check failed: %s\n", file, line, expression);
    std::abort();
}

#define CHECK(expr) do { if (!(expr)) ::test::fail(__FILE__, __LINE__, #expr); } while (false)

template<class T>
using Values = std::array<T, mxfp4::block_size>;

inline constexpr std::array modes{
    mxfp4::Mode::AbsMax, mxfp4::Mode::MseOptimal,
    mxfp4::Mode::ImportanceWeighted, mxfp4::Mode::StochasticRounding
};

template<class T>
mxfp4::Block encode_one(const Values<T>& x, mxfp4::Options options = {},
                         std::span<const T> weights = {}) {
    mxfp4::Block block;
    CHECK(mxfp4::encode(x, std::span{&block, 1}, options, weights));
    return block;
}

template<class T>
Values<T> decode_one(const mxfp4::Block& block, mxfp4::Backend backend = mxfp4::Backend::Auto) {
    Values<T> out;
    CHECK(mxfp4::decode(std::span{&block, 1}, out, backend));
    return out;
}

template<class T>
bool identical(T a, T b) {
    return std::memcmp(&a, &b, sizeof(T)) == 0;
}

} // namespace test
