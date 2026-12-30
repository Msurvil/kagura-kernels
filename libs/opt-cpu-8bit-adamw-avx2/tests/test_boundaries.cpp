#include "support.hpp"

#include <limits>

namespace test {

void invalid_input() {
    using opt8bit::Optimizer;
    constexpr auto adam = opt8bit::Algorithm::adamw;
    constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
    constexpr auto inf = std::numeric_limits<float>::infinity();
    test::rejects([&] { Optimizer opt(1, adam, {.beta1 = nan}); });
    test::rejects([&] { Optimizer opt(1, adam, {.beta1 = -0.01f}); });
    test::rejects([&] { Optimizer opt(1, adam, {.beta2 = 1}); });
    test::rejects([&] { Optimizer opt(1, adam, {.epsilon = 0}); });
    test::rejects([&] { Optimizer opt(1, adam, {.weight_decay = inf}); });
    test::rejects([&] { Optimizer opt(1, adam, {.max_grad_norm = -1}); });
    test::rejects([&] { Optimizer opt(1, adam, {}, {.threads = 0}); });
    test::rejects([&] { Optimizer opt(1, adam, {}, {.chunk_blocks = 0}); });
    test::rejects([&] { Optimizer opt(1, static_cast<opt8bit::Algorithm>(93)); });
    test::rejects([&] { opt8bit::Reference opt(1, adam, {.beta1 = 1}); });

    Optimizer opt(2, adam);
    std::array<float, 2> w{1, 2}, g{3, 4};
    const std::array<float, 1> short_g{3};
    std::array<float, 3> shared{1, 2, 3};
    auto left = std::span(shared).first(2);
    auto right = std::span(shared).last(2);
    test::rejects([&] { opt.step(left, right, 1); });
    test::rejects([&] { opt.step(right, left, 1); });
    CHECK(shared[0] == 1 && shared[1] == 2 && shared[2] == 3);
    test::rejects([&] { opt.step(w, short_g, 1); });
    test::rejects([&] { opt.step(std::span(w).first(1), g, 1); });
    for (float lr : {-1.0f, nan, inf}) {
        test::rejects([&] { opt.step(w, g, lr); });
    }
    CHECK(w[0] == 1 && w[1] == 2 && opt.steps() == 0);
    CHECK(opt.momentum().scales.front() == 0);
    test::rejects<std::out_of_range>([&] { opt.momentum().at(2); });
    opt.step(w, w, 0.25f);
    CHECK(w[0] < 1 && w[1] < 2 && opt.steps() == 1);
}

void storage(std::size_t n) {
    const auto blocks = opt8bit::block_count(n);
    const opt8bit::Execution e{.threads = 4, .chunk_blocks = 1};
    opt8bit::Optimizer a(n, opt8bit::Algorithm::adamw, {}, e);
    opt8bit::Optimizer l(n, opt8bit::Algorithm::lion, {}, e);
    opt8bit::Reference fp(n, opt8bit::Algorithm::adamw);
    opt8bit::Reference fp_lion(n, opt8bit::Algorithm::lion);
    CHECK(a.size() == n && l.size() == n);
    CHECK(a.code_bytes() * 4 == fp.state_bytes());
    CHECK(l.code_bytes() * 8 == fp.state_bytes());
    CHECK(l.code_bytes() * 4 == fp_lion.state_bytes());
    CHECK(a.state_bytes() == 2 * (n + blocks * sizeof(float)));
    CHECK(a.state_bytes() == 2 * l.state_bytes());
    CHECK(l.variance().codes.empty() && l.variance().scales.empty());

    std::vector<float> w(n + 2, 42), g(n);
    auto slice = std::span(w).subspan(1, n);
    for (auto* opt : {&a, &l}) {
        opt->step(slice, g, 0.25f);
        CHECK(opt->steps() == 1);
        for (auto x : w) {
            CHECK(x == 42);
        }
        for (auto scale : opt->momentum().scales) {
            CHECK(scale == 0);
        }
        for (auto code : opt->momentum().codes) {
            CHECK(code == opt8bit::codebook(opt8bit::Moment::momentum).zero());
        }
    }
    if (n != 0) {
        g.back() = -1;
        a.step(slice, g, 0.125f);
        CHECK(slice.back() > 42 && w.front() == 42 && w.back() == 42);
        CHECK(a.momentum().scales.back() > 0);
    }
}

void extreme_scales() {
    const auto limit = std::numeric_limits<std::size_t>::max();
    CHECK(opt8bit::block_count(limit) == limit / 256 + 1);
    opt8bit::Optimizer opt(257, opt8bit::Algorithm::lion, {.beta2 = 0},
                           {.threads = 4, .chunk_blocks = limit});
    std::vector<float> g(257), w(257);
    g.front() = std::numeric_limits<float>::denorm_min();
    g.back() = -1e32f;
    opt.step(w, g, 0.1f);
    CHECK(opt.momentum().at(0) == g.front());
    CHECK(opt.momentum().at(256) == g.back());

    opt8bit::Optimizer clipped(257, opt8bit::Algorithm::adamw, {.max_grad_norm = 1});
    clipped.step(w, g, 1);
    CHECK(std::isfinite(w.back()) && w.back() > 1);
    CHECK(clipped.variance().scales.back() < 0.002f);
}

} // namespace test

int main() {
    test::invalid_input();
    for (auto n : {0, 1, 7, 8, 9, 255, 256, 257, 1023, 1024, 1025, 32769}) {
        test::storage(n);
    }
    test::extreme_scales();
}
