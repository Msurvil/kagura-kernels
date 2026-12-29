#include "test_support.hpp"

#include <cstring>
#include <limits>

namespace {

template<class T>
void check_bits(const std::vector<T>& a, const std::vector<T>& b) {
    test::check(a.size() == b.size());
    test::check(std::memcmp(a.data(), b.data(), sizeof(T) * a.size()) == 0);
}

template<class T>
void check_parity(std::size_t n, std::size_t block) {
    const auto target = qhr::avx2_available() ? qhr::Backend::avx2 : qhr::Backend::automatic;
    for (bool randomized : {false, true}) {
        const auto seed = randomized ? std::optional<std::uint64_t>{0xfeedface} : std::nullopt;
        const qhr::Plan<T> reference(n, block, seed, qhr::Backend::scalar);
        const qhr::Plan<T> candidate(n, block, seed, target);
        for (unsigned trial = 0; trial < 4; ++trial) {
            auto input = test::samples<T>(n, trial);
            for (std::size_t i = 0; i < n; ++i) {
                if (trial == 1) {
                    input[i] = std::ldexp(input[i], static_cast<int>(i % 141) - 70);
                } else if (trial == 2) {
                    input[i] = std::copysign(T{0}, input[i]);
                } else if (trial == 3) {
                    input[i] = std::copysign(std::numeric_limits<T>::denorm_min(), input[i]);
                }
            }
            auto a = input;
            auto b = input;
            reference.forward(a);
            candidate.forward(b);
            ::check_bits(a, b);
            reference.inverse(a);
            candidate.inverse(b);
            ::check_bits(a, b);
            a = input;
            b = input;
            reference.inverse(a);
            candidate.inverse(b);
            ::check_bits(a, b);
        }
    }
}

} // namespace

int main() {
    std::puts(qhr::avx2_available() ? "scalar vs AVX2/FMA" : "scalar vs automatic fallback");
    for (std::size_t n = 1; n <= 8192; n *= 2) {
        ::check_parity<float>(n, n);
        ::check_parity<double>(n, n);
    }
    for (std::size_t n : {2304, 5120}) {
        ::check_parity<float>(n, 128);
        ::check_parity<double>(n, 128);
    }
}
