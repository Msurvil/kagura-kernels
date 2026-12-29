#pragma once

#include <atomic>
#include <chrono>
#include <string>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace support {

inline std::string unique_name() {
    static std::atomic<unsigned> serial{};
#ifdef _WIN32
    const auto pid = _getpid();
#else
    const auto pid = getpid();
#endif
    const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
    return "pair_" + std::to_string(pid) + "_" + std::to_string(tick) + "_" +
           std::to_string(serial.fetch_add(1));
}

} // namespace support
