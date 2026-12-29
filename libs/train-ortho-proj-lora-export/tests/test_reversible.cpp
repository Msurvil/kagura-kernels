#include "support.hpp"

#include <array>
#include <limits>

using namespace ortho_lora;

int main() {
    // Equal corrections at very different magnitudes erase the low bits of W.
    const std::array<float, 4> original{0x1p-60f, 4.f, -0.f, -2.25f};
    const std::array<float, 2> u{0.6f, 0.8f};
    auto layer = factorize("q.weight", {2, 2, 1}, original, u, 1.f);
    auto w = original;
    std::array<float, 4> memory{};
    WeightEdit edit(layer, w, memory);
    CHECK(test::identical(original, memory));
    for (float alpha : {1.f, -3.125f, 0.5f}) {
        edit.apply(alpha);
        CHECK(edit.alpha() == alpha);
        for (std::size_t i = 0; i < w.size(); ++i) {
            const double delta = static_cast<double>(alpha) * layer.b[i / 2] * layer.a[i % 2];
            CHECK(w[i] == static_cast<float>(original[i] + delta));
        }
        CHECK(w[0] - alpha * layer.b[0] * layer.a[0] != original[0]);
        edit.apply(-alpha);
        CHECK(edit.alpha() == 0);
        CHECK(test::identical(w, original));
    }
    edit.apply(0.25f);
    const auto quarter = w;
    edit.apply(1.f);
    edit.apply(-1.f);
    CHECK(test::identical(w, quarter));
    edit.apply(-0.25f);
    CHECK(test::identical(w, original));

    // An overflow late in a render restores the entire previous state.
    Layer extreme{"k.weight", {2, 1, 1}, {0.25f, 1.f}, {std::numeric_limits<float>::max()}};
    std::array<float, 2> values{0, 0}, backup{};
    WeightEdit guarded(extreme, values, backup);
    guarded.apply(0.5f);
    const auto previous = values;
    REJECT(guarded.apply(1.f));
    CHECK(guarded.alpha() == 0.5);
    CHECK(test::identical(previous, values));
    guarded.apply(-0.5f);
    CHECK(test::identical(values, backup));
}
