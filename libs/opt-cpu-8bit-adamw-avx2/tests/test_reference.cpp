#include "support.hpp"

namespace test {

void adamw() {
    const opt8bit::Parameters p{.beta1 = 0.5f, .beta2 = 0.75f, .epsilon = 0.125f,
                                .weight_decay = 0.25f, .max_grad_norm = 2.5f};
    opt8bit::Reference optimizer(3, opt8bit::Algorithm::adamw, p);
    std::array<float, 3> w{1, -2, 4}, g{3, -4, 0};
    optimizer.step(w, g, 0.25f);
    CHECK(optimizer.momentum()[0] == 0.75f && optimizer.momentum()[1] == -1);
    CHECK(optimizer.variance()[0] == 0.5625f && optimizer.variance()[1] == 1);
    CHECK(w[0] == 0.9375f - 0.25f * (1.5f / 1.625f));
    CHECK(w[1] == -1.875f + 0.25f * (2.0f / 2.125f));
    CHECK(w[2] == 3.75f);
    const auto previous = w[0];
    g.fill(0);
    optimizer.step(w, g, 0.25f);
    CHECK(optimizer.steps() == 2);
    CHECK(optimizer.momentum()[0] == 0.375f);
    CHECK(optimizer.variance()[0] == 0.421875f);
    const double expected = previous * 0.9375 - 0.25 * 0.5 / (std::sqrt(0.421875 / 0.4375) + 0.125);
    CHECK(std::abs(w[0] - expected) < 1e-7);
}

void lion() {
    const opt8bit::Parameters p{.beta1 = 0.5f, .beta2 = 0.75f, .weight_decay = 0.5f};
    opt8bit::Reference optimizer(3, opt8bit::Algorithm::lion, p);
    std::array<float, 3> w{2, -2, 1}, g{2, -2, 0};
    optimizer.step(w, g, 0.25f);
    CHECK(optimizer.variance().empty());
    CHECK(optimizer.momentum()[0] == 0.5f && optimizer.momentum()[1] == -0.5f);
    CHECK(w[0] == 1.5f && w[1] == -1.5f && w[2] == 0.875f);
    g = {-0.5f, 1, -1};
    optimizer.step(w, g, 0.25f);
    CHECK(w[0] == 1.3125f); // exact cancellation, decay only
    CHECK(w[1] == -1.5625f && w[2] == 1.015625f);
    CHECK(optimizer.momentum()[0] == 0.25f);
    CHECK(optimizer.momentum()[1] == -0.125f);
}

} // namespace test

int main() {
    test::adamw();
    test::lion();
}
