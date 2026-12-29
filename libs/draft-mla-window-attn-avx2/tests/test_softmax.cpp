#include "test_support.hpp"

int main() {
    // One-hot values expose every probability directly in the output.
    tests::Example<float> ex({16, 16, 0, 1, 1, 1, 16});
    std::fill(ex.q.begin(), ex.q.end(), 0.0f);
    std::fill(ex.v.begin(), ex.v.end(), 0.0f);
    ex.q[0] = 4;
    for (std::size_t i = 0; i < 16; ++i) {
        ex.v[16 * i + i] = 1.0f;
    }
    const auto distribution = [&](const std::array<float, 16>& logits) {
        for (std::size_t i = 0; i < 16; ++i) {
            ex.k[16 * i] = logits[i];
        }
        ex.compare();
        double sum = 0.0;
        for (float probability : ex.out) {
            tests::check(probability >= 0 && probability <= 1, "invalid probability");
            sum += probability;
        }
        tests::check(std::abs(sum - 1.0) <= 3e-7, "probabilities do not sum to one");
    };
    distribution({0, -1, -2, -3, -4, -20, -50, -75, -87, -89, -95, -100, -103, -104, -120, -1000});
    tests::check(ex.out[11] > 0 && ex.out[13] == 0, "subnormal range");
    distribution({1000, 999, 998, -1000, 1000, 995, 998, -256, -999, -50, 997, 998, 999, 999, 998, 997});
    tests::check(ex.out[0] == ex.out[4] && ex.out[3] == 0, "tied maxima or extreme gap");

    std::array<float, 16> logits{};
    logits.fill(-10000.0f);
    distribution(logits);
    tests::check(std::all_of(ex.out.begin(), ex.out.end(), [](float p) { return p == 0.0625f; }),
                 "all-negative equal logits");

    for (int step = -128; step <= 128; ++step) {
        logits[0] = 0;
        for (int j = 1; j < 16; ++j) {
            logits[j] = (0.5f - static_cast<float>(j)) * 0.69314718f + static_cast<float>(step) / 512;
        }
        distribution(logits);
    }
    tests::Example<float> full({384, 384, 381, 1, 3, 1, 41});
    std::fill(full.k.begin(), full.k.end(), 0.0f);
    std::fill(full.v.begin(), full.v.end(), 4.0f);
    full.compare();

    // A dominant first token followed by 383 tiny contributions must still
    // preserve a constant V, even if each update is below half an output ulp.
    std::fill(full.q.begin(), full.q.end(), 0.0f);
    for (std::size_t h = 0; h < full.c.num_q_heads; ++h) {
        full.q[h * full.c.head_dim] = std::sqrt(static_cast<float>(full.c.head_dim));
    }
    for (std::size_t slot = 0; slot < full.c.capacity; ++slot) {
        full.k[slot * full.c.head_dim] = slot == full.c.first ? 0.0f : -17.4f;
    }
    full.compare();
}
