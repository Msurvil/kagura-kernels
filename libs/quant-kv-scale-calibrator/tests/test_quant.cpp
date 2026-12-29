#include "check.hpp"
#include "kvcal/calibration.hpp"
#include <algorithm>
#include <array>

namespace test {

void check_chunks(kvcal::Format f, std::uint32_t group_size) {
    const kvcal::Spec spec{4, 3, 13, group_size, f};
    const auto elements = spec.elements_per_token();
    const auto groups = spec.scales_per_token();
    const auto bytes = spec.bytes_per_token();
    constexpr std::size_t tokens = 7;
    std::vector<float> input(tokens * elements);
    for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<float>(static_cast<int>((i * 31) % 97) - 48) / 11;
    const auto table = kvcal::calibrate(spec, input);
    std::vector<kvcal::Statistics> stats(groups);
    CHECK(table == kvcal::calibrate(spec, input, kvcal::Method::absmax, {}, stats));
    std::vector<kvcal::Scale> per_token(groups * tokens);
    kvcal::calibrate_tokens(spec, input, per_token, kvcal::Method::mse);
    for (bool dynamic : {false, true}) {
        std::vector<std::uint8_t> batch(tokens * bytes), streamed(tokens * bytes);
        std::vector<float> restored(input.size()), streamed_output(input.size());
        const auto& scales = dynamic ? per_token : table.scales;
        kvcal::quantize(spec, input, scales, batch);
        kvcal::dequantize(spec, batch, scales, restored);
        for (std::size_t t = 0; t < tokens; ++t) {
            const auto x = std::span(input).subspan(t * elements, elements);
            const auto params = std::span(scales).subspan(dynamic ? t * groups : 0, groups);
            const auto buffer = std::span(streamed).subspan(t * bytes, bytes);
            if (dynamic) {
                const auto local = kvcal::calibrate(spec, x, kvcal::Method::mse);
                CHECK(std::equal(params.begin(), params.end(), local.scales.begin()));
            }
            kvcal::quantize(spec, x, params, buffer);
            kvcal::dequantize(spec, buffer, params, std::span(streamed_output).subspan(t * elements, elements));
        }
        CHECK(batch == streamed && restored == streamed_output);
    }
}

} // namespace test

int main() {
    using kvcal::Format;
    for (const auto f : {Format::i8_symmetric, Format::i8_asymmetric, Format::u4_symmetric,
                         Format::u4_asymmetric, Format::e4m3}) {
        test::check_chunks(f, 1);
        test::check_chunks(f, 5);
        test::check_chunks(f, 13);
    }
    // Symmetric signed INT8 excludes -128 and rounds half steps away from zero.
    const kvcal::Spec key{3, 1, 3, 1, Format::i8_symmetric};
    const std::array<kvcal::Scale, 3> scales{{{1, 0}, {2, 0}, {0.25f, 0}}};
    const std::array<float, 6> x{-300, -1, 0.375f, 127.5f, 17, -0.0625f};
    std::array<std::uint8_t, 6> bytes{};
    kvcal::quantize(key, x, scales, bytes);
    CHECK((bytes == std::array<std::uint8_t, 6>{129, 255, 2, 127, 9, 0}));
    std::array<float, 6> out{};
    kvcal::dequantize(key, bytes, scales, out);
    CHECK((out == std::array<float, 6>{-127, -2, 0.5f, 127, 18, 0}));

    // A three-element group boundary splits a byte. Each head has its own pad.
    const kvcal::Spec value{0, 2, 5, 3, Format::u4_asymmetric};
    const std::array<float, 20> v{-1, 0, 14, 0, 30, -15, -2, 0, 1, 15,
                                  0, 6, 30, -30, 0, 0, 0, 0, -7, 8};
    std::array<kvcal::Scale, 8> params{};
    kvcal::calibrate_tokens(value, v, params);
    CHECK((params[0] == kvcal::Scale{1, 1}));
    CHECK((params[1] == kvcal::Scale{2, 0}));
    CHECK((params[2] == kvcal::Scale{1, 15}));
    CHECK((params[5] == kvcal::Scale{2, 15}));
    CHECK((params[6] == kvcal::Scale{1, 0}));
    std::array<std::uint8_t, 12> packed;
    packed.fill(255);
    kvcal::quantize(value, v, params, packed);
    CHECK((packed == std::array<std::uint8_t, 12>{
        0x10, 0x0f, 0x0f, 0xd0, 0x1f, 0x0f, 0x30, 0x0f, 0x0f, 0, 0, 0x0f}));
    std::array<float, 20> restored{};
    kvcal::dequantize(value, packed, params, restored);
    CHECK(v == restored);

    const kvcal::Spec symmetric{1, 1, 3, 3, Format::u4_symmetric};
    const std::array<float, 3> signs{-7, 0, 7};
    auto table = kvcal::calibrate(symmetric, signs);
    CHECK((table.scales[0] == kvcal::Scale{1, 8}));
    std::array<std::uint8_t, 2> nibbles{};
    kvcal::quantize(symmetric, signs, table.scales, nibbles);
    CHECK(nibbles[0] == 0x81 && nibbles[1] == 0x0f);

    const kvcal::Spec affine{0, 1, 3, 3, Format::i8_asymmetric};
    const std::array<float, 3> a{-17, 0, 238};
    table = kvcal::calibrate(affine, a);
    CHECK((table.scales[0] == kvcal::Scale{1, -111}));
    std::array<std::uint8_t, 3> affine_codes{};
    kvcal::quantize(affine, a, table.scales, affine_codes);
    CHECK((affine_codes == std::array<std::uint8_t, 3>{128, 145, 127}));

    // Every affine code maps back to itself for an exactly representable step.
    for (const auto format : {Format::i8_asymmetric, Format::u4_asymmetric}) {
        const kvcal::Spec s{2, 1, 1, 1, format};
        const int limit = format == Format::i8_asymmetric ? 256 : 16;
        const std::array<kvcal::Scale, 1> scale{{{0.25f, limit == 256 ? -42 : 5}}};
        for (int i = 0; i < limit; ++i) {
            const std::array<std::uint8_t, 1> code{static_cast<std::uint8_t>(i)};
            std::array<std::uint8_t, 1> again{};
            std::array<float, 1> result{};
            kvcal::dequantize(s, code, scale, result);
            kvcal::quantize(s, result, scale, again);
            CHECK(again == code);
        }
    }
}
