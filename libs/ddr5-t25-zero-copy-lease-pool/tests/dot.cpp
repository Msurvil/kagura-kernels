// SPDX-License-Identifier: MIT
#include "check.hpp"
#include <t25/dot.hpp>
#include <t25/lease_pool.hpp>

#include <bit>
#include <cstdint>
#include <vector>

namespace {

void parity(std::size_t n, int mode) {
    t25::lease_pool<std::int8_t> table(1);
    auto weights = std::make_unique<std::int8_t[]>(n + 3);
    std::vector<std::uint8_t> activations(n + 1);
    std::int64_t reference = 0;
    for (std::size_t i = 0; i < n; ++i) {
        auto& x = activations[i + 1];
        auto& w = weights[i + 3];
        if (mode == 0) {
            x = static_cast<std::uint8_t>(37 * i + 9);
            w = std::bit_cast<std::int8_t>(static_cast<std::uint8_t>(29 * i + i / 17));
        } else {
            x = 255;
            w = static_cast<std::int8_t>(mode > 0 ? 127 : -128);
        }
        reference += static_cast<std::int64_t>(x) * w;
    }
    const auto* original = weights.get();
    const auto id = table.publish(0, std::move(weights), n + 3);
    auto held = table.try_acquire(id);
    CHECK(held && held.view().data() == original);
    auto a = std::span(activations).subspan(1);
    auto w = held.view().subspan(3);
    CHECK(t25::dot_u8s8(a, w) == reference);
    CHECK(!t25::dot_u8s8(activations, w));
}

} // namespace

int main() {
    CHECK(t25::dot_u8s8({}, {}) == 0);
    for (int mode : {-1, 0, 1}) {
        for (std::size_t n = 0; n <= 129; ++n) {
            parity(n, mode);
        }
        for (auto n : {1023u, 32767u, 32768u, 32769u, 65537u, 131101u}) {
            parity(n, mode);
        }
    }
    const auto backend = t25::active_dot_backend();
    std::printf("dot parity passed (%s)\n", backend == t25::dot_backend::avx_vnni ? "AVX-VNNI" :
                                            backend == t25::dot_backend::avx2 ? "AVX2" : "scalar");
}
