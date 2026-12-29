#include "check.hpp"

#include <limits>

using namespace adamw8;

static void sizes(std::size_t width) {
    for (const auto n : std::vector<std::size_t>{0, 1, 2, 7, 8, 9, 31, 63, 64, 65, 71, 72, 127, 128,
             width - 1, width, width + 1, width + 63, width + 64, width + 65, 3 * width + 7}) {
        Config c;
        c.block_size = width;
        c.threads = 3;
        AdamW8 q(n, c);
        AdamW32 fp(n);
        check(q.moments().state_bytes() == 2 * n + (n > 0 && n < 64 ? 8 : 0));
        if (n >= 64) check(4 * q.moments().state_bytes() == fp.state_bytes());
        check(q.threads() == std::max<std::size_t>(1, std::min(c.threads, q.moments().blocks())));
        std::vector<float> guarded(n + 2, 1.0f), g(n), x(n, 1);
        auto w = std::span(guarded).subspan(1, n);
        for (std::size_t i = 0; i < n; ++i) g[i] = (i % 2 ? -1 : 1) * float(1 + i % 5);
        fp.step(x, g);
        q.step(w, g);
        check(std::equal(w.begin(), w.end(), x.begin()));
        for (int k = 0; k < 3; ++k) q.step(w, g);
        check(q.steps() == (n ? 4 : 0) && fp.steps() == (n ? 1 : 0));
        check(guarded.front() == 1 && guarded.back() == 1);
        for (auto value : w) check(std::isfinite(value) && value != 1);
    }
}

int main() {
    sizes(256);
    sizes(2048);
    rejects([] { Moments state(64, 128); });
    rejects([] { AdamW8 q(1, {.threads = 0}); });
    rejects([] { AdamW32 fp(1, {.beta1 = 1}); });
    rejects([] { AdamW32 fp(1, {.beta2 = -1}); });
    rejects([] { AdamW32 fp(1, {.eps = 0}); });
    rejects([] { AdamW32 fp(1, {.weight_decay = -1}); });
    rejects([] { AdamW32 fp(1, {.learning_rate = std::numeric_limits<float>::infinity()}); });
    rejects([] { AdamW32 fp(1, {.max_grad_norm = std::numeric_limits<float>::quiet_NaN()}); });
    rejects<std::length_error>([] { Moments state(std::numeric_limits<std::size_t>::max()); });

    Moments state(257);
    std::vector<float> x(257, 1), g(257, 2), bad(256);
    state.store(x, g);
    rejects([&] { state.load(x, bad); });
    rejects([&] { state.store(bad, g); });
    rejects<std::out_of_range>([&] { (void)state.scales(2); });
    g.back() = -1;
    rejects([&] { state.store(x, g); });
    g.back() = std::numeric_limits<float>::infinity();
    rejects([&] { state.store(x, g); });
    check(state.scales(1).v == 2);
    AdamW8 q(x.size());
    AdamW32 fp(x.size());
    rejects([&] { q.step(x, bad); });
    rejects([&] { q.step(bad, g); });
    rejects([&] { fp.step(x, bad); });
    check(q.steps() == 0 && fp.steps() == 0 && x.front() == 1);
    if (!avx2_available())
        rejects<std::runtime_error>([] { AdamW8 q(1, {.backend = Backend::avx2}); });
}
