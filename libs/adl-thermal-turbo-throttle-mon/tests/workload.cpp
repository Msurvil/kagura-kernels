// SPDX-License-Identifier: MIT
#include "check.hpp"
#include "workload.hpp"

#include <vector>

int main() {
    std::vector<std::uint8_t> a(1'048'593, 255);
    std::vector<std::int8_t> b(a.size(), -128);
    for (const auto& kernel : workload::available()) {
        std::printf("Checking %s\n", kernel.name);
        // Full-range pairs overflow i16, and the long sum wraps i32 lanes.
        CHECK(kernel.run(a.data(), b.data(), a.size()) ==
              static_cast<std::uint32_t>(-32640LL * static_cast<std::int64_t>(a.size())));
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = static_cast<std::uint8_t>(i * 79 + 117);
        b[i] = static_cast<std::int8_t>(i * 41 + 61);
    }
    for (const auto& kernel : workload::available()) {
        for (std::size_t offset = 0; offset < 32; ++offset) {
            std::int64_t sum = 0;
            for (std::size_t n = 0; n < 513; ++n) {
                CHECK(kernel.run(a.data() + offset, b.data() + 31 - offset, n) ==
                      static_cast<std::uint32_t>(sum));
                sum += a[offset + n] * b[31 - offset + n];
            }
        }
        CHECK(kernel.run(a.data(), b.data(), a.size()) ==
              workload::scalar(a.data(), b.data(), a.size()));
    }
}
