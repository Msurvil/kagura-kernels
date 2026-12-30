#pragma once

#include <lora/merge.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace test {
using std::size_t;
using Vector = std::vector<double>;

inline void require(bool result, const char* expression, const char* file, int line) {
    if (!result) {
        std::fprintf(stderr, "%s:%d failed %s\n", file, line, expression);
        std::abort();
    }
}
#define CHECK(expression) ::test::require(bool(expression), #expression, __FILE__, __LINE__)

template<class Error, class Fn>
void rejects(Fn fn) {
    try {
        fn();
    } catch (const Error&) {
        return;
    }
    CHECK(false);
}

struct Sequence {
    std::uint64_t state = 723;
    double next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return double(state >> 11) * 0x1p-52 - 1;
    }
};

template<lora::Real T>
struct Data {
    std::vector<std::vector<T>> a, b;
    std::vector<lora::Adapter<T>> inputs;

    Data(size_t rows, size_t cols, std::initializer_list<size_t> ranks) {
        Sequence gen;
        for (size_t rank : ranks) {
            a.emplace_back(rank * cols);
            b.emplace_back(rows * rank);
            for (T& v : a.back()) v = T(gen.next());
            for (T& v : b.back()) v = T(gen.next());
            inputs.push_back({a.back(), b.back(), rank, double(rank)});
        }
    }
};

template<lora::Real T>
Vector multiply(lora::Shape shape, const std::vector<T>& a, const std::vector<T>& b) {
    Vector out(shape.rows * shape.cols);
    for (size_t i = 0; i < shape.rows; ++i)
        for (size_t j = 0; j < shape.cols; ++j)
            for (size_t h = 0; h < shape.rank_out; ++h)
                out[i * shape.cols + j] += double(b[i * shape.rank_out + h]) * a[h * shape.cols + j];
    return out;
}

template<lora::Real T>
struct Result {
    std::vector<T> a, b;
    lora::Report report;
    Vector reconstructed;
    Result(lora::Shape s, lora::Workspace<T>& work, std::span<const lora::Adapter<T>> inputs,
           std::span<const double> weights = {})
        : a(s.rank_out * s.cols), b(s.rows * s.rank_out),
          report(work.merge(inputs, a, b, weights)), reconstructed(test::multiply(s, a, b)) {}
};

template<class X, class Y>
double error(const X& expected, const Y& actual) {
    CHECK(expected.size() == actual.size());
    double total = 0, diff = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        total = std::hypot(total, double(expected[i]));
        diff = std::hypot(diff, double(actual[i]) - expected[i]);
    }
    return total == 0 ? diff : diff / total;
}

template<class X>
double norm(const X& x) {
    double total = 0;
    for (auto value : x) total = std::hypot(total, double(value));
    return total;
}

inline Vector identity(size_t n) {
    Vector result(n * n);
    for (size_t i = 0; i < n; ++i) result[i * n + i] = 1;
    return result;
}

inline Vector row_delta(lora::Options options, const std::vector<Vector>& values) {
    Vector unit{1}, out(values.front().size());
    std::vector<lora::Adapter<double>> inputs;
    for (const auto& row : values) inputs.push_back({row, unit, 1, 1});
    lora::Workspace<double> work({1, out.size(), 1}, inputs, options);
    work.delta(inputs, out);
    return out;
}

} // namespace test
