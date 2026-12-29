#include "kvcal/attention.hpp"
#include "kvcal/calibration.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace {

using Clock = std::chrono::steady_clock;
using kvcal::Format;
using kvcal::Method;
constexpr std::uint32_t heads = 8, channels = 128, tokens = 4096, queries = 4;
constexpr std::size_t elements = tokens * heads * channels;
constexpr kvcal::AttentionShape shape{heads, heads, channels};

struct Layer {
    std::vector<float> keys, values, q, reconstructed_k, reconstructed_v;
    std::vector<std::uint8_t> bytes;
    std::vector<kvcal::Scale> value_scales;

    Layer() : keys(elements), values(elements), q(queries * heads * channels),
              reconstructed_k(elements), reconstructed_v(elements), bytes(elements),
              value_scales(elements / 32) {}

    void generate(std::uint32_t layer) {
        std::uint32_t state = 0x53ad9c7bu + layer;
        const auto uniform = [&] {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            return static_cast<float>(state >> 8) / 16777216.0f;
        };
        for (auto& x : q) x = 0.5f + uniform();
        for (auto& x : keys) x = 2 * uniform() - 1;
        for (auto& x : values) x = 2 * uniform() - 1;
        // One negative spike per key channel, eight simultaneous spikes per affected row.
        for (std::size_t h = 0; h < heads; ++h) {
            for (std::size_t d = 0; d < channels; ++d) {
                const auto t = (d / 8 + 97 * layer + 29 * h) % tokens;
                keys[(t * heads + h) * channels + d] = -64 - 48 * uniform();
            }
        }
    }

    void round_trip(kvcal::Spec spec, std::span<const float> input,
                    std::span<const kvcal::Scale> scales, std::span<float> output) {
        const auto payload = std::span(bytes).first(tokens * spec.bytes_per_token());
        kvcal::quantize(spec, input, scales, payload);
        kvcal::dequantize(spec, payload, scales, output);
    }

    kvcal::Distortion verify() const {
        return kvcal::verify_attention(shape, q, keys, values, reconstructed_k, reconstructed_v);
    }
};

void print_metrics(std::string_view name, const kvcal::Distortion& report) {
    std::cout << name << "  max_abs_err " << report.max_abs_err << "  output KL " << report.kl
              << "  attention KL " << report.attention_kl << "  SQNR " << report.sqnr_db << " dB\n";
}

void compare(Layer& data, kvcal::Spec k, kvcal::Spec v, const kvcal::Distortion& baseline) {
    std::cout << "Layer 0, identical queries and inputs\n";
    print_metrics("K8V4 absmax", baseline);
    const auto weights = kvcal::attention_weights(shape, data.q, data.keys);
    for (const auto method : {Method::p999, Method::mse}) {
        const auto table = kvcal::calibrate(k, data.keys, method,
            method == Method::mse ? std::span<const double>(weights) : std::span<const double>{});
        data.round_trip(k, data.keys, table.scales, data.reconstructed_k);
        print_metrics(method == Method::mse ? "K8V4 weighted MSE" : "K8V4 p99.9", data.verify());
    }
    k.format = v.format = Format::e4m3;
    const auto fp = kvcal::calibrate(k, data.keys);
    kvcal::calibrate_tokens(v, data.values, data.value_scales);
    data.round_trip(k, data.keys, fp.scales, data.reconstructed_k);
    data.round_trip(v, data.values, data.value_scales, data.reconstructed_v);
    print_metrics("FP8 KV absmax", data.verify());
    std::cout << std::flush;
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--quick")) {
        std::cerr << "Usage: kv_calib_bench [--quick]\n";
        return 2;
    }
    const std::uint32_t layers = argc == 2 ? 1 : 40;
    std::cout << "K8V4 absmax, " << layers << " layers, " << heads << " heads, D=" << channels
              << ", T=" << tokens << ", queries/head=" << queries << '\n';
    Layer data;
    double seconds = 0, signal = 0, noise = 0;
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        const kvcal::Spec k{layer, heads, channels, 1, Format::i8_symmetric};
        const kvcal::Spec v{layer, heads, channels, 32, Format::u4_asymmetric};
        data.generate(layer);
        const auto begin = Clock::now();
        const auto keys = kvcal::calibrate(k, data.keys);
        kvcal::calibrate_tokens(v, data.values, data.value_scales);
        seconds += std::chrono::duration<double>(Clock::now() - begin).count();

        data.round_trip(k, data.keys, keys.scales, data.reconstructed_k);
        data.round_trip(v, data.values, data.value_scales, data.reconstructed_v);
        const auto result = data.verify();
        signal += result.signal_energy;
        noise += result.error_energy;
        if (layer == 0) compare(data, k, v, result);
    }
    const double samples = 2.0 * elements * layers;
    std::cout << std::fixed << std::setprecision(3)
              << "Calibration " << seconds << " s, " << seconds * 1000 / layers << " ms/layer, "
              << samples / seconds / 1e6 << " M elements/s, "
              << samples * sizeof(float) / seconds / 1e9 << " GB/s\n"
              << "Aggregate attention SQNR " << 10 * std::log10(signal / noise) << " dB\n";
    return signal > 0 && noise > 0 && std::isfinite(noise) ? 0 : 1;
}
