// SPDX-License-Identifier: MIT
#pragma once

#include <safetensors/safetensors.hpp>

#include <cstdlib>
#include <iostream>
#include <utility>

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::cerr << __FILE__ << '(' << __LINE__ << ") failed " << #__VA_ARGS__ << '\n'; \
    std::abort(); \
} } while (false)

template<class T>
T success(safetensors::Result<T> result) {
    if (const auto* e = std::get_if<safetensors::Error>(&result)) {
        std::cerr << e->message() << " at " << e->position << '\n';
        std::abort();
    }
    return std::get<T>(std::move(result));
}

template<class T>
safetensors::Error failure(const safetensors::Result<T>& result, safetensors::ErrorCode code) {
    const auto* e = std::get_if<safetensors::Error>(&result);
    CHECK(e);
    if (e->code != code) {
        std::cerr << "Expected " << safetensors::Error{code, 0}.message()
                  << ", got " << e->message() << " at " << e->position << '\n';
        std::abort();
    }
    return *e;
}
