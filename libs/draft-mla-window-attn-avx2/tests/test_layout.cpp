#include "test_support.hpp"

int main() {
    constexpr dm::Config c{2, 2, 1, 1, 15, 3, 16};
    // Force unaligned query, KV and output rows. Only the workspace is aligned.
    alignas(32) std::array<float, 242> q{}, out{};
    alignas(32) std::array<float, 98> keys{}, values{};
    alignas(32) std::array<float, 16> work{};
    out.fill(-42.0f);
    for (std::size_t g = 0; g < 3; ++g) {
        keys[1 + 32 * g + 15] = 4.0f;
        for (std::size_t j = 0; j < 16; ++j) {
            const float base = static_cast<float>(g * 4) + static_cast<float>(j) / 16;
            values[1 + 32 * g + j] = base + 2;
            values[1 + 32 * g + 16 + j] = base;
        }
    }
    for (std::size_t h = 0; h < 15; ++h) {
        q[1 + 16 * h + 15] = (static_cast<float>(h) - 7) / 4;
    }
    const dm::KVCache<float> kv{std::span(keys).subspan(1, 96), std::span(values).subspan(1, 96)};
    const auto status = dm::attention_forward(c, std::span(q).subspan(1, 240), kv,
                                               std::span(out).subspan(1, 240), work);
    tests::check(status == dm::Status::ok, "unaligned tensors rejected");
    tests::check(out.front() == -42 && out.back() == -42, "output canary");
    for (std::size_t h = 0; h < 15; ++h) {
        // Physical slot zero is the second token. Its logit is 4*q/sqrt(16) = q.
        const double p = 1.0 / (1.0 + std::exp(-static_cast<double>(q[1 + h * 16 + 15])));
        for (std::size_t j = 0; j < 16; ++j) {
            const double expected = 4.0 * static_cast<double>(h / 5) +
                                    static_cast<double>(j) / 16 + 2.0 * p;
            tests::check(std::abs(out[1 + h * 16 + j] - expected) <= 1e-5, "GQA mapping or scale");
        }
    }
}
