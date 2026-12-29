#pragma once

#include <swiglu_q8/swiglu_q8.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <source_location>

namespace test {

namespace sq = swiglu_q8;
inline constexpr sq::Precision modes[] = {sq::Precision::fp32, sq::Precision::bf16};

inline void require(bool ok, std::source_location here = std::source_location::current()) {
    if (!ok) {
        std::fprintf(stderr, "%s(%u) check failed in %s\n", here.file_name(),
                     static_cast<unsigned>(here.line()), here.function_name());
        std::abort();
    }
}

inline bool identical(const sq::Block& a, const sq::Block& b) {
    return std::memcmp(&a, &b, sizeof(a)) == 0;
}

struct Errors {
    int max_q = 0;
    double min_cosine = 1.0;
};

inline void verify(const sq::Block& actual, const sq::Block& gold, Errors& errors) {
    test::require(std::isfinite(actual.d) && actual.d >= 0.0f);
    test::require(std::abs(double(actual.d) - gold.d) <= double(gold.d) * 1e-6);
    double xx = 0.0, yy = 0.0, xy = 0.0;
    for (int h = 0; h < 2; ++h) {
        int sum = 0;
        for (int j = h * 16; j < (h + 1) * 16; ++j) {
            const int q = actual.qs[j];
            test::require(q >= -127 && q <= 127 && actual.uq[j] == q + 128);
            sum += q;
            errors.max_q = std::max(errors.max_q, std::abs(q - gold.qs[j]));
            const double x = q * double(actual.d);
            const double y = gold.qs[j] * double(gold.d);
            xx += x * x;
            yy += y * y;
            xy += x * y;
        }
        test::require(actual.bsums[h] == sum && actual.bsums[h] == gold.bsums[h]);
    }
    const double cosine = xx == 0.0 || yy == 0.0 ? double(xx == yy) : xy / std::sqrt(xx * yy);
    errors.min_cosine = std::min(errors.min_cosine, cosine);
    test::require(cosine >= 0.9999 && errors.max_q <= 1);
}

} // namespace test
