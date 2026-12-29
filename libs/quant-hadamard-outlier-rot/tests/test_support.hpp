#pragma once

#include <qhr/hadamard.hpp>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <source_location>

namespace test {

inline constexpr auto backends = std::array{qhr::Backend::scalar, qhr::Backend::automatic};

inline void check(bool ok, std::source_location loc = std::source_location::current()) {
    if (!ok) {
        std::fprintf(stderr, "%s(%u) check failed in %s\n", loc.file_name(),
                     static_cast<unsigned>(loc.line()), loc.function_name());
        std::abort();
    }
}

template<class Exception, class F>
void throws(F&& action, std::source_location loc = std::source_location::current()) {
    try {
        action();
    } catch (const Exception&) {
        return;
    }
    test::check(false, loc);
}

template<class T>
std::vector<T> samples(std::size_t n, unsigned seed = 619) {
    std::mt19937 rng(seed);
    std::vector<T> row(n);
    for (auto& value : row) {
        value = static_cast<T>(static_cast<double>(rng()) * 0x1p-31 - 1.0);
    }
    return row;
}

template<class T>
double norm(const std::vector<T>& row) {
    double sum = 0;
    for (T value : row) {
        sum += static_cast<double>(value) * value;
    }
    return std::sqrt(sum);
}

template<class T>
double distance(const std::vector<T>& a, const std::vector<T>& b) {
    test::check(a.size() == b.size());
    double sum = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double error = static_cast<double>(a[i]) - b[i];
        sum += error * error;
    }
    return std::sqrt(sum);
}

} // namespace test
