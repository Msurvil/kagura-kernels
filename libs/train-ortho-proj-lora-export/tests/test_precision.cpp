#include "support.hpp"

#include <algorithm>
#include <limits>

using namespace ortho_lora;

namespace {
void all_finite(Precision type, unsigned mantissa_bits, int bias) {
    // Build exact FP32 values arithmetically, independently of the codec.
    std::vector<float> values;
    std::vector<std::uint16_t> patterns;
    const unsigned unit = 1u << mantissa_bits;
    for (unsigned bits = 0; bits <= 65535; ++bits) {
        const int exp = static_cast<int>((bits & 32767u) >> mantissa_bits);
        if (exp == 2 * bias + 1) continue;
        const auto significand = (exp ? unit : 0u) + bits % unit;
        const float magnitude = std::ldexp(static_cast<float>(significand),
                                           std::max(exp, 1) - bias - static_cast<int>(mantissa_bits));
        values.push_back(bits >= 32768 ? -magnitude : magnitude);
        patterns.push_back(static_cast<std::uint16_t>(bits));
    }
    Adapter sample{"llama", 1.f, {{"m.weight", {values.size(), 1, 1}, values, {1.f}}}};
    const auto encoded = encode_gguf(sample, {type});
    const auto& report = encoded.report.tensors[0];
    CHECK(report.changed == 0 && report.max_abs == 0 && report.rmse == 0);
    const auto start = encoded.bytes.size() - 32 - 2 * patterns.size();
    for (std::size_t j = 0; j < patterns.size(); ++j) {
        CHECK(encoded.bytes[start + j * 2] == std::byte(patterns[j] & 255u));
        CHECK(encoded.bytes[start + j * 2 + 1] == std::byte(patterns[j] >> 8));
    }
    const auto decoded = decode_gguf(encoded.bytes);
    CHECK(test::identical(values, decoded.layers.front().a));
    CHECK(encode_gguf(decoded).bytes == encoded.bytes);
}

void rounding(Precision type, float step, float minimum) {
    const std::vector<float> inputs{1.f + step / 2, 1.f + 1.5f * step, -1.f - 1.5f * step,
                                    -minimum / 2, minimum * 1.5f, -0.f};
    const std::vector<float> expected{1.f, 1.f + 2 * step, -1.f - 2 * step, -0.f, 2 * minimum, -0.f};
    Adapter sample{"llama", 1.f, {{"m.weight", {6, 1, 1}, inputs, {2.f}}}};
    const auto data = encode_gguf(sample, {type});
    const auto actual = decode_gguf(data.bytes);
    CHECK(test::identical(actual.layers[0].a, expected));
    CHECK(data.report.bytes == data.bytes.size());
    CHECK(data.report.tensors.size() == 2);
    const auto& error = data.report.tensors[0];
    CHECK(error.name == "m.weight.lora_a" && error.precision == type);
    CHECK(error.elements == 6 && error.changed == 5);
    CHECK(error.max_abs == step / 2);
    double squares = 0;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const double difference = static_cast<double>(inputs[i]) - expected[i];
        squares += difference * difference;
    }
    CHECK(std::abs(error.rmse - std::sqrt(squares / 6)) < 1e-15);
    CHECK(data.report.tensors[1].changed == 0);

    sample.layers[0].b.front() = std::numeric_limits<float>::max();
    REJECT(encode_gguf(sample, {type}));
}
} // namespace

int main() {
    all_finite(Precision::fp16, 10, 15);
    all_finite(Precision::bf16, 7, 127);
    rounding(Precision::fp16, 0x1p-10f, 0x1p-24f);
    rounding(Precision::bf16, 0x1p-7f, 0x1p-133f);
    auto limit = test::example();
    limit.layers[0].b[1] = 65519.f;
    const auto rounded = decode_gguf(encode_gguf(limit, {Precision::fp16}).bytes);
    CHECK(rounded.layers[0].b[1] == 65504.f);
    limit.layers[0].b[1] = -65520.f;
    REJECT(encode_gguf(limit, {Precision::fp16}));
}
