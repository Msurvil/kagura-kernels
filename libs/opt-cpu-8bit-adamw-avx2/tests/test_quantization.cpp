#include "support.hpp"

#include <bit>

namespace test {

void check_levels(opt8bit::Moment kind) {
    const auto& book = opt8bit::codebook(kind);
    const auto& values = book.values();
    const auto& edges = book.lower_bounds();
    CHECK(values.front() == (kind == opt8bit::Moment::momentum ? -1.0f : 0.0f));
    CHECK(values.back() == 1.0f);
    CHECK(values[book.zero()] == 0);
    CHECK(book.encode(-0.0f) == book.zero());
    CHECK(book.encode(-2.0f) == 0);
    CHECK(book.encode(2.0f) == 255);
    for (std::size_t i = 0; i < 256; ++i) {
        CHECK(book.encode(values[i]) == i);
        CHECK(book.decode(static_cast<std::uint8_t>(i), 0.375f) == 0.375f * values[i]);
        if (i) {
            CHECK(values[i - 1] < values[i]);
            CHECK(book.encode(edges[i]) == i);
            CHECK(book.encode(std::nextafter(edges[i], -2.0f)) == i - 1);
        }
    }
    // Every possible prefix in [-1,1] must contain at most one rounding boundary.
    for (std::uint32_t prefix = 0; prefix <= 0x3f80; prefix += 2) {
        const auto a = std::bit_cast<float>(prefix << 16);
        const auto b = std::bit_cast<float>((prefix << 16) | 0x1ffffu);
        CHECK(book.encode(b) - book.encode(a) <= 1);
        CHECK(book.encode(-a) - book.encode(-b) <= 1);
    }
    CHECK(book.encode(0x1.04p-56f) == book.zero());
    CHECK(book.encode(-0x1.04p-56f) == book.zero());
}

void check_kernel_edges() {
    const auto& signed_map = opt8bit::codebook(opt8bit::Moment::momentum);
    const auto& unsigned_map = opt8bit::codebook(opt8bit::Moment::variance);
    std::vector<float> g;
    for (std::size_t i = 1; i < 256; ++i) {
        const auto m = signed_map.lower_bounds()[i];
        const auto root = std::sqrt(unsigned_map.lower_bounds()[i]);
        for (const auto value : {m, root, -root}) {
            g.push_back(std::nextafter(value, -1.0f));
            g.push_back(value);
            g.push_back(std::nextafter(value, 1.0f));
        }
    }
    // Insert a maximum in every block without discarding any boundary probes.
    for (std::size_t i = 0; i < g.size(); i += opt8bit::block_size) {
        g.insert(g.begin() + i, 1.0f);
    }
    opt8bit::Optimizer optimizer(g.size(), opt8bit::Algorithm::adamw, {.beta1 = 0, .beta2 = 0});
    std::vector<float> w(g.size());
    optimizer.step(w, g, 0);
    for (std::size_t i = 0; i < g.size(); ++i) {
        CHECK(optimizer.momentum().codes[i] == signed_map.encode(g[i]));
        CHECK(optimizer.variance().codes[i] == unsigned_map.encode(g[i] * g[i]));
    }
}

void check_mixed_curvature() {
    // Losing v while retaining m can turn an almost flat coordinate into a large step.
    opt8bit::Optimizer opt(3, opt8bit::Algorithm::adamw);
    std::array<float, 3> w{}, g{1.0f, 1.0e-5f, -1.0e-6f};
    opt.step(w, g, 0.01f);
    for (int i : {1, 2}) {
        CHECK(opt.momentum().at(i) != 0);
        CHECK(opt.variance().at(i) > 0);
    }
    g.fill(0);
    opt.step(w, g, 0.01f);
    CHECK(std::abs(w[1]) < 0.03f && std::abs(w[2]) < 0.03f);
}

} // namespace test

int main() {
    test::check_levels(opt8bit::Moment::momentum);
    test::check_levels(opt8bit::Moment::variance);
    test::check_kernel_edges();
    test::check_mixed_curvature();
}
