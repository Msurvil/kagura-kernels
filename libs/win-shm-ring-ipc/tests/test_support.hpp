// SPDX-License-Identifier: MIT
#pragma once
#include "win_shm_ring/shm_ring.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#define CHECK(...) do { if (!(__VA_ARGS__)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed " #__VA_ARGS__); } while (false)

namespace test {
inline std::string unique_name() {
#ifdef _WIN32
    const auto pid = _getpid();
#else
    const auto pid = getpid();
#endif
    return "shm_ring_test_" + std::to_string(pid);
}

template<class T>
auto bytes(T& value) {
    static_assert(std::is_trivially_copyable_v<T>);
    return std::as_writable_bytes(std::span<T, 1>(&value, 1));
}

template<class Test>
int run(Test body) {
    try {
        body();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
} // namespace test
