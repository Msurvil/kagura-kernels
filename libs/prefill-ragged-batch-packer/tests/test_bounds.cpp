#include "check.hpp"

#include <limits>

int main() {
    using ragged::bf16;
    using ragged::fp8_e4m3;
    using ragged::index;
    using ragged::status;
    constexpr std::array<index, 3> cu{0, 1, 3};
    std::array<float, 12> input{};
    std::array<bf16, 12> output;
    output.fill(123);
    const auto saved = output;
    CHECK(ragged::pack_padded<float, bf16>({}, 3, 2, input, output) == status::invalid_offsets);
    for (auto offsets : {std::array<index, 3>{1, 2, 3}, {0, -1, 0}, {0, 2, 1}}) {
        CHECK(ragged::pack_padded<float, bf16>(offsets, 3, 2, input, output)
              == status::invalid_offsets);
    }
    CHECK(ragged::pack_padded<float, bf16>(cu, 0, 2, input, output) == status::invalid_shape);
    CHECK(ragged::pack_padded<float, bf16>(cu, 3, 1, input, output) == status::invalid_shape);
    constexpr auto limit = (std::numeric_limits<std::size_t>::max)();
    CHECK(ragged::pack_padded<float, bf16>(cu, 3, limit, input, output) == status::overflow);
    CHECK(ragged::unpack_last<float, bf16>(cu, limit, input, output) == status::overflow);
    CHECK(ragged::pack_padded<float, bf16>(cu, 3, 2, std::span(input).first(11), output)
          == status::buffer_too_short);
    CHECK(ragged::pack_padded<float, bf16>(cu, 3, 2, input, std::span(output).first(8))
          == status::buffer_too_short);
    CHECK(ragged::unpack_padded<float, bf16>(cu, 3, 2, input, std::span(output).first(11))
          == status::buffer_too_short);
    CHECK(ragged::unpack_last<float, bf16>(cu, 3, std::span(input).first(8), output)
          == status::buffer_too_short);
    CHECK(ragged::unpack_last<float, bf16>(cu, 3, input, std::span(output).first(5))
          == status::buffer_too_short);

    std::array<std::span<const float>, 2> in_views{input, std::span(input).last(5)};
    std::array<std::span<bf16>, 2> out_views{std::span(output).first(3), std::span(output).last(5)};
    CHECK(ragged::pack_scattered<float, bf16>(cu, 3, in_views, output)
          == status::buffer_too_short);
    CHECK(ragged::unpack_scattered<float, bf16>(cu, 3, input, out_views)
          == status::buffer_too_short);
    CHECK(ragged::pack_scattered<float, bf16>(cu, 3, {}, output) == status::buffer_too_short);
    CHECK(ragged::unpack_scattered<float, bf16>(cu, 3, input, {}) == status::buffer_too_short);
    CHECK(ragged::pack_padded<float, bf16>(cu, 3, 2, input, output,
          {static_cast<ragged::backend>(100)}) == status::unsupported_backend);
    if (!ragged::avx2_available()) {
        CHECK(ragged::pack_padded<float, bf16>(cu, 3, 2, input, output, {ragged::backend::avx2})
              == status::unsupported_backend);
    }
    CHECK(output == saved);

    std::array<fp8_e4m3, 9> packed;
    packed.fill(71);
    std::array<float, 3> scales{1, 1, 1};
    ragged::options opt{};
    opt.row_scales = std::span(scales).first(2);
    CHECK(ragged::pack_padded<float, fp8_e4m3>(cu, 3, 2, input, packed, opt)
          == status::buffer_too_short);
    for (float bad : {0.0f, -1.0f, std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::quiet_NaN()}) {
        opt = {ragged::backend::automatic, bad};
        CHECK(ragged::pack_padded<float, fp8_e4m3>(cu, 3, 2, input, packed, opt)
              == status::invalid_scale);
        scales.back() = bad;
        opt.row_scales = scales;
        CHECK(ragged::pack_padded<float, fp8_e4m3>(cu, 3, 2, input, packed, opt)
              == status::invalid_scale);
        CHECK(ragged::unpack_last<fp8_e4m3, float>(cu, 3, packed, input, opt)
              == status::invalid_scale);
    }
    for (auto v : packed) CHECK(v == 71);
    for (auto v : input) CHECK(v == 0);

    constexpr std::array<index, 1> no_batch{0};
    constexpr std::array<index, 3> empty{0, 0, 0};
    CHECK(ragged::pack_padded<float, bf16>(no_batch, 7, 3, {}, {}) == status::ok);
    CHECK(ragged::unpack_padded<bf16, float>(empty, 7, 0, {}, {}) == status::ok);
    CHECK(ragged::pack_padded<bf16, bf16>(empty, 7, 0, {}, {}) == status::ok);
    std::array<std::span<const float>, 2> null_views{};
    CHECK(ragged::pack_scattered<float, bf16>(empty, 7, null_views, {}) == status::ok);
}
