// SPDX-License-Identifier: MIT
#pragma once

#include "kld/store.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace test {
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string(__FILE__) + " line " + std::to_string(__LINE__) + " failed " #expr); } while (false)

template<class Error = std::exception, class Function>
void rejects(Function f) {
    try {
        f();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected an exception");
}

inline std::vector<float> logits(std::size_t n, double phase) {
    std::vector<float> x(n);
    for (std::size_t i = 0; i < n; ++i)
        x[i] = static_cast<float>(1.25 * std::sin(0.13 * i + phase) + 0.4 * std::cos(i * 0.9));
    return x;
}

void backend_parity();
void gradient();
void temperature();
void extremes();
void reference();
} // namespace test
