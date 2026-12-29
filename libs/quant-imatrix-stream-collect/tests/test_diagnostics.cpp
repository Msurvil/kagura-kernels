#include "test.hpp"

namespace {
imatrix::Diagnostics diagnose(std::size_t width, std::span<const float> values) {
    imatrix::Tensor t(width);
    t.add(values);
    return t.diagnose();
}
}

int main() {
    constexpr float odd[] = {1, 0, 1, -32, 2};
    auto d = ::diagnose(5, odd);
    CHECK(d.dead_channels == std::vector<std::size_t>{1});
    CHECK(d.max_to_median == 1024);
    CHECK(d.extreme_dynamic_range());

    constexpr float even[] = {2, -100, 4, 1};
    d = ::diagnose(4, even);
    CHECK(d.dead_channels.empty());
    CHECK(d.max_to_median == 1000);
    CHECK(!d.extreme_dynamic_range());

    constexpr float zeros[] = {0, -0.0f, 0, 0};
    d = ::diagnose(4, zeros);
    CHECK(d.max_to_median == 0 && !d.extreme_dynamic_range());
    CHECK(d.dead_channels == std::vector<std::size_t>{0, 1, 2, 3});

    constexpr float sparse[] = {0, 0, 0, 0, 4, 0};
    d = ::diagnose(3, sparse);
    CHECK(std::isinf(d.max_to_median) && d.extreme_dynamic_range());
    CHECK(d.dead_channels == std::vector<std::size_t>{0, 2});

    constexpr float tiny[] = {std::numeric_limits<float>::denorm_min()};
    d = ::diagnose(1, tiny);
    CHECK(d.max_to_median == 1 && d.dead_channels.empty());
}
