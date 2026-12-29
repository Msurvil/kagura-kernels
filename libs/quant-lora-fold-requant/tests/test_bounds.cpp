#include "support.hpp"

int main() {
    using test::Bytes;
    using test::Floats;
    using qlfr::Format;
    using qlfr::Status;
    constexpr auto mx = Format::mxfp8;
    constexpr auto invalid = static_cast<Format>(77);
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    constexpr auto inf = std::numeric_limits<float>::infinity();
    CHECK(qlfr::encoded_size(mx, 2, 33) == 132);
    CHECK(qlfr::encoded_size(mx, 0, 1) == 0);
    CHECK(qlfr::encoded_size(mx, 1, 0) == 0);
    CHECK(qlfr::encoded_size(mx, limit, limit) == 0);
    CHECK(qlfr::encoded_size(invalid, 1, 1) == 0);
    CHECK(qlfr::scratch_elements(9, 13, 4) == 52);
    CHECK(qlfr::scratch_elements(1, limit, 4) == 0);
    CHECK(qlfr::scratch_elements(1, 10, 0) == 0);
    CHECK(qlfr::scratch_elements(limit, 10, 2) == 20);

    Bytes bytes(66);
    Bytes out(66, 0xff);
    Floats scratch(64);
    Floats a(32), b(2);
    const qlfr::Matrix base{2, 32, mx, bytes};
    const qlfr::Output output{mx, out};
    qlfr::Adapter ad{1, 1, b, a};
    const std::span<const qlfr::Adapter> stack(&ad, 1);
    CHECK(qlfr::fold(base, stack, output, scratch, {0}).status == Status::invalid_shape);
    CHECK(qlfr::fold(base, stack, {invalid, out}, scratch).status == Status::invalid_format);
    CHECK(qlfr::fold(base, stack, {mx, {}}, scratch).status == Status::size_mismatch);
    CHECK(qlfr::fold({2, 32, mx, {}}, stack, output, scratch).status == Status::size_mismatch);
    CHECK(qlfr::fold(base, stack, output, std::span(scratch).first(31)).status == Status::insufficient_scratch);
    CHECK(qlfr::fold(base, stack, output, a, {1}).status == Status::overlap);
    ad.rank = 0;
    CHECK(qlfr::estimate(base, stack, mx, scratch).status == Status::invalid_adapter);
    ad.rank = limit;
    CHECK(qlfr::estimate(base, stack, mx, scratch).status == Status::invalid_adapter);
    ad.rank = 2;
    CHECK(qlfr::fold(base, stack, output, scratch).status == Status::invalid_adapter);
    ad = {1, inf, b, a};
    CHECK(qlfr::fold(base, stack, output, scratch).status == Status::invalid_adapter);
    ad = {1, 1, b, a};
    a[1] = inf;
    CHECK(qlfr::fold(base, stack, output, scratch).status == Status::invalid_data);
    a[1] = 0;
    CHECK(out == Bytes(66, 0xff));

    Bytes shifted(67);
    CHECK(qlfr::fold({2, 32, mx, std::span(shifted).first(66)}, {},
                     {mx, std::span(shifted).subspan(1)}, scratch).status == Status::overlap);
    auto raw = std::span(reinterpret_cast<std::uint8_t*>(scratch.data()), 66);
    CHECK(qlfr::fold(base, {}, {mx, raw}, scratch).status == Status::overlap);
    CHECK(qlfr::quantize_block(mx, std::span(scratch).first(32), raw.first(33)) == Status::overlap);
    CHECK(qlfr::quantize_block(mx, scratch, raw.first(33)) == Status::size_mismatch);
    CHECK(qlfr::dequantize_block(mx, raw.first(32), a) == Status::size_mismatch);
    CHECK(qlfr::quantize_block(mx, {}, raw.first(33)) == Status::size_mismatch);

    bytes[0] = 255;
    CHECK(qlfr::estimate(base, {}, mx, scratch).status == Status::invalid_data);
    bytes[0] = 254;
    bytes[1] = 0x7e;
    CHECK(qlfr::estimate(base, {}, mx, scratch).status == Status::invalid_data);
    bytes[0] = 127;
    bytes[1] = 0xff;
    CHECK(qlfr::estimate(base, {}, mx, scratch).status == Status::invalid_data);
    Bytes q8(34);
    q8[1] = 0xfc;
    CHECK(qlfr::dequantize_block(Format::q8_0, q8, a) == Status::invalid_data);
}
