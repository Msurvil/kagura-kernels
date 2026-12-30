#pragma once
#include "data.hpp"
#include <cstdio>
#include <cstdlib>

namespace test {
inline void check(bool value, const char* expr, const char* file, int line) {
    if (!value) {
        std::fprintf(stderr, "%s(%d) failed check %s\n", file, line, expr);
        std::abort();
    }
}
template<class F>
void formats(F f) {
    f.template operator()<kquant::SB4>();
    f.template operator()<kquant::SB5>();
    f.template operator()<kquant::SB6>();
}

template<class F>
void backends(F f) {
    using enum kquant::Backend;
    for (auto b : {scalar, avx2, vnni, automatic})
        if (kquant::available(b)) f(b);
}
} // namespace test

#define CHECK(expr) test::check(bool(expr), #expr, __FILE__, __LINE__)
