#include "support.hpp"

#include <numeric>

namespace {

long double divergence(const tk64::Top64& a, const tk64::Top64& b) {
    const auto p = a.probabilities();
    const auto q = b.probabilities();
    CHECK(std::abs(std::accumulate(p.begin(), p.end(), a.p_tail) - 1) < 2e-14);
    CHECK(std::abs(std::accumulate(q.begin(), q.end(), b.p_tail) - 1) < 2e-14);
    CHECK(a.p_tail == b.p_tail);
    long double kl = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        if (p[i] == 0) continue;
        CHECK(q[i] > 0);
        kl += p[i] * std::log(static_cast<long double>(p[i]) / q[i]);
    }
    CHECK(kl > -2e-14L);
    CHECK(kl <= tk64::kl_bound + 2e-14L);
    CHECK(kl <= 1e-4L);
    return kl;
}

} // namespace

int main() {
    using namespace tk64;
    test::Random rng;
    std::vector<Top64> samples;
    std::array<float, k> grid{};
    // Alternate both sides of the rounding boundary, near the worst KL case.
    for (std::size_t i = 1; i < k; ++i) {
        const float half = -(static_cast<float>(i) + 0.5f) / 8192;
        grid[i] = (i & 1) ? half : std::nextafter(half, 0.0f);
    }
    samples.push_back(extract_top64(grid));
    const float high = std::numeric_limits<float>::max();
    const float inf = std::numeric_limits<float>::infinity();
    grid.fill(-inf);
    grid[0] = high;
    grid[1] = 0;
    grid[2] = -high;
    samples.push_back(extract_top64(grid));
    for (auto& x : grid) x = rng.score() * 1e20f;
    samples.push_back(extract_top64(grid));
    grid[0] = 0;
    grid[1] = -65534.0f / 8192;
    grid[2] = -65535.0f / 8192;
    for (std::size_t i = 3; i < k; ++i) grid[i] = grid[i - 1] - 8;
    samples.push_back(extract_top64(grid));
    for (unsigned t = 0; t < 512; ++t) {
        std::vector<float> scores(64 + rng.next() % 5000);
        const auto scale = std::ldexp(1.0f, int(t % 16) - 6);
        for (auto& x : scores) x = rng.score() * scale;
        samples.push_back(extract_top64(scores));
        for (auto& x : scores) x = std::abs(x);
        samples.push_back(extract_probabilities(scores));
    }
    // Stress the rounding check when an FP32 ulp crosses the quantizer step.
    for (int exponent = 7; exponent <= 16; ++exponent) {
        for (float sign : {-1.0f, 1.0f}) {
            const auto center = std::ldexp(sign, exponent);
            for (int t = 0; t < 40; ++t) {
                for (auto& x : grid) x = center + rng.score() * 0.75f;
                samples.push_back(extract_top64(grid));
            }
        }
    }
    const auto file = test::encode(samples);
    Top64Reader reader(test::bytes(file));
    long double largest = 0;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const auto back = reader.read(i);
        test::compare(samples[i], back);
        largest = std::max(largest, divergence(samples[i], back));
        divergence(back, samples[i]);
    }
    CHECK(largest > 0.9L * kl_bound);
    std::cout << "Maximum forward KL in nats " << largest << '\n';
}
