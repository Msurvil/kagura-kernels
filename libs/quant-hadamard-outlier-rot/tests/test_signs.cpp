#include "test_support.hpp"

#include <string_view>

namespace {

template<class T>
void check_signs(std::uint64_t seed, std::string_view expected, qhr::Backend backend) {
    const auto n = expected.size();
    const qhr::Plan<T> diagonal(n, 1, seed, backend);
    std::vector<T> signs(n, 1);
    diagonal.forward(signs);
    for (std::size_t i = 0; i < n; ++i) {
        test::check(signs[i] == (expected[i] == '-' ? -1 : 1));
    }

    const qhr::Plan<T> rotated(n, 16, seed, backend);
    const qhr::Plan<T> plain(n, 16, std::nullopt, backend);
    const auto input = test::samples<T>(n);
    auto forward = input;
    auto inverse = input;
    rotated.forward(forward);
    rotated.inverse(inverse);
    auto signed_input = input;
    auto transformed = input;
    plain.forward(transformed);
    for (std::size_t i = 0; i < n; ++i) {
        signed_input[i] *= signs[i];
        transformed[i] *= signs[i];
    }
    plain.forward(signed_input);
    test::check(forward == signed_input);
    test::check(inverse == transformed);
    test::check(forward != inverse);

    auto fresh = input;
    qhr::Plan<T>(n, 16, seed, backend).forward(fresh);
    test::check(fresh == forward);
}

} // namespace

int main() {
    for (auto backend : test::backends) {
        ::check_signs<float>(0, "-++-+++-+-+-----+-+----+--++---+", backend);
        ::check_signs<double>(0x0123456789abcdefULL, "+-+-++---+-+--+-++--++--++-+++++", backend);
        ::check_signs<float>(UINT64_MAX, "--++---+-++-+-+-+++++-+++--+-++-", backend);
    }
}
