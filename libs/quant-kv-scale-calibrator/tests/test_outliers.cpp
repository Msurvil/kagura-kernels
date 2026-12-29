#include "check.hpp"
#include "kvcal/attention.hpp"
#include "kvcal/calibration.hpp"
#include <array>

int main() {
    using kvcal::Method;
    constexpr std::size_t tokens = 4096, d = 16;
    const kvcal::AttentionShape shape{1, 1, d};
    const kvcal::Spec key{0, 1, d, 1, kvcal::Format::i8_symmetric};
    const kvcal::Spec value{0, 1, d, 8, kvcal::Format::u4_asymmetric};
    std::vector<float> k(tokens * d), v(k.size()), k_hat(k.size()), v_hat(k.size()), q(12 * d);
    std::uint32_t state = 42;
    const auto uniform = [&] {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(state >> 8) / 16777216.0f;
    };
    for (auto& x : q) x = 0.5f + uniform();
    for (std::size_t i = 0; i < k.size(); ++i) {
        k[i] = 2 * uniform() - 1;
        v[i] = k[i] + 0.2f * (2 * uniform() - 1);
    }
    // Each channel has one spike on a token with little attention mass.
    for (std::size_t j = 0; j < d; ++j) k[j * d + j] = -254;
    const auto weights = kvcal::attention_weights(shape, q, k);
    std::vector<std::uint8_t> kb(k.size()), vb(tokens * value.bytes_per_token());
    std::vector<kvcal::Scale> vs(tokens * value.scales_per_token());
    kvcal::calibrate_tokens(value, v, vs);
    kvcal::quantize(value, v, vs, vb);
    kvcal::dequantize(value, vb, vs, v_hat);

    const auto measure = [&](Method method, std::span<const double> w = {}) {
        const auto t = kvcal::calibrate(key, k, method, w);
        kvcal::quantize(key, k, t.scales, kb);
        kvcal::dequantize(key, kb, t.scales, k_hat);
        const auto r = kvcal::verify_attention(shape, q, k, v, k_hat, v_hat);
        std::cout << "attention KL " << r.attention_kl << " max error " << r.max_abs_err
                  << " output KL " << r.kl << " SQNR " << r.sqnr_db << '\n';
        return r;
    };
    const auto baseline = measure(Method::absmax);
    const auto percentile = measure(Method::p999);
    const auto uniform_mse = measure(Method::mse);
    const auto weighted = measure(Method::mse, weights);
    for (auto r : {percentile, weighted}) {
        CHECK(r.max_abs_err < 0.25 * baseline.max_abs_err);
        CHECK(r.kl < 0.1 * baseline.kl);
        CHECK(r.attention_kl < 0.75 * baseline.attention_kl);
        CHECK(r.sqnr_db > baseline.sqnr_db + 3);
    }
    CHECK(weighted.rmse < 0.75 * uniform_mse.rmse);
}
