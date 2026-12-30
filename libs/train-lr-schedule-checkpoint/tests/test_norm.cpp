#include "check.hpp"
#include "trs/grad_clip.hpp"

#include <cstring>
#include <limits>
#include <vector>

namespace {

void verify(std::span<const float> values) {
    const double scalar = trs::global_norm(values, trs::Kernel::Scalar);
    const double dispatched = trs::global_norm(values);
    CHECK(test::same(scalar, dispatched));
    long double gold = 0;
    for (const long double x : values) {
        gold += x * x;
    }
    const auto expected = static_cast<double>(std::sqrt(gold));
    CHECK(std::abs(expected - scalar) <= 1e-12 * expected);

    std::vector<float> a(values.begin(), values.end());
    auto b = a;
    const trs::ClipConfig config{scalar * 0.371, 0};
    trs::GradClipTracker first(config), second(config);
    const auto ref = first.clip(a, trs::Kernel::Scalar);
    const auto simd = second.clip(b);
    CHECK(test::same(ref.norm, simd.norm));
    CHECK(test::same(ref.coefficient, simd.coefficient));
    CHECK(first.state() == second.state());
    if (!a.empty()) {
        CHECK(std::memcmp(a.data(), b.data(), values.size_bytes()) == 0);
        for (std::size_t i = 0; i < values.size(); ++i) {
            CHECK(a[i] == static_cast<float>(values[i] * ref.coefficient));
        }
    }
}

} // namespace

int main() {
    std::cout << "AVX2/FMA enabled " << trs::avx2_available() << '\n';
    std::uint64_t seed = 75;
    std::vector<float> g(65539);
    for (auto& x : g) {
        x = static_cast<float>(test::draw(seed) >> 40) / 8388608.0f - 1;
    }
    for (std::size_t i = 0; i <= 256; ++i) {
        ::verify(std::span(g).subspan(i % 16, i));
    }
    ::verify(g);
    std::fill(g.begin(), g.end(), 0);
    ::verify(g);
    std::fill(g.begin(), g.end(), std::numeric_limits<float>::denorm_min());
    ::verify(g);
    CHECK(trs::global_norm(g) > 0);
    for (std::size_t i = 0; i < g.size(); i += 3) {
        g[i] = -std::numeric_limits<float>::max();
    }
    ::verify(g);
    CHECK(std::isfinite(trs::global_norm(g)));
    g[16] = std::numeric_limits<float>::infinity();
    CHECK(std::isinf(trs::global_norm(g)));
    g[32] = std::numeric_limits<float>::quiet_NaN();
    CHECK(std::isnan(trs::global_norm(g)));
}
