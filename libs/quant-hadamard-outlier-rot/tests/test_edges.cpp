#include "test_support.hpp"

#include <limits>
#include <stdexcept>

namespace {

template<class T>
void check_boundaries() {
    for (auto backend : test::backends) {
        for (std::size_t n = 1; n <= 1024; n *= 2) {
            const qhr::Plan<T> plan(n, 0, 0, backend);
            test::check(plan.block_size() == n);
            for (std::size_t offset = 0; offset < 32 / sizeof(T); ++offset) {
                std::vector<T> buffer(n + offset + 1, T{1});
                buffer.back() = T{37};
                auto row = std::span<T>(buffer).subspan(offset, n);
                plan.forward(row);
                test::check(buffer.back() == T{37});
                plan.inverse(row);
                test::check(buffer.back() == T{37});
                for (std::size_t i = 0; i < offset; ++i) {
                    test::check(buffer[i] == T{1});
                }
                for (T value : row) {
                    test::check(std::abs(value - T{1}) < 1e-5);
                }
            }
        }
    }
}

} // namespace

int main() {
    using Plan = qhr::Plan<float>;
    test::throws<std::invalid_argument>([] { Plan invalid(0); });
    test::throws<std::invalid_argument>([] { Plan invalid(0, 1); });
    test::throws<std::invalid_argument>([] { Plan invalid(5120); });
    test::throws<std::invalid_argument>([] { Plan invalid(12, 3); });
    test::throws<std::invalid_argument>([] { Plan invalid(12, 8); });
    test::throws<std::invalid_argument>([] { Plan invalid(8, 16); });
    test::throws<std::invalid_argument>([] { Plan invalid(8, 0, 0, static_cast<qhr::Backend>(99)); });
    test::throws<std::length_error>([] { Plan invalid(std::numeric_limits<std::size_t>::max(), 1, 1); });
    if (!qhr::avx2_available()) {
        test::throws<std::runtime_error>([] { Plan invalid(8, 0, 0, qhr::Backend::avx2); });
    }
    const Plan plan(8);
    test::check(plan.backend() == (qhr::avx2_available() ? qhr::Backend::avx2 : qhr::Backend::scalar));
    auto input = test::samples<float>(9);
    const auto original = input;
    test::throws<std::invalid_argument>([&] { plan.inverse(input); });
    test::throws<std::invalid_argument>([&] { plan.forward(std::span<float>(input).first(7)); });
    test::throws<std::invalid_argument>([&] { plan.forward({}); });
    test::check(input == original);
    ::check_boundaries<float>();
    ::check_boundaries<double>();
}
