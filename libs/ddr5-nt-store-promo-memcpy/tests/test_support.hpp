#pragma once

#include <ddr5/promo_memcpy.hpp>

#include <stdexcept>

namespace test {

struct Copier {
    const char* name;
    decltype(&ddr5::copy_nt) copy;
};

inline constexpr Copier copiers[] = {
    {"nt", ddr5::copy_nt},
    {"regular", ddr5::copy_regular},
    {"memcpy", ddr5::copy_memcpy},
};

inline void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void guard_pages();

} // namespace test
