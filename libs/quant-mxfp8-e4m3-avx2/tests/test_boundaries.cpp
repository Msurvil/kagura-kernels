#include "test_support.hpp"

namespace {
void exercise(decltype(&mxfp8::scalar::encode) encode, decltype(&mxfp8::scalar::decode) decode) {
    alignas(32) std::array<float, 98> in, out;
    alignas(32) std::array<mxfp8::Block, 5> blocks;
    for (std::size_t i = 0; i < in.size(); ++i) {
        in[i] = static_cast<float>(i) - 50;
    }
    const mxfp8::Block guard{{0x12, 0x34}, 0x56};
    blocks.fill(guard);
    out.fill(-12345.0f);
    const auto original_blocks = blocks;
    const auto original_out = out;
    auto packed = std::span(blocks).subspan(1, 3);
    auto source = std::span(in).subspan(1, 96);
    auto destination = std::span(out).subspan(1, 96);
    CHECK(encode({}, {}));
    CHECK(decode({}, {}));
    for (unsigned n : {0u, 1u, 31u, 32u, 64u, 95u, 97u}) {
        CHECK(!encode(std::span(in).first(n), packed));
        CHECK(!decode(packed, std::span(out).first(n)));
        CHECK(!mxfp8::scalar::dot(packed, std::span(in).first(n)));
        CHECK(!mxfp8::avx2::dot(packed, std::span(in).first(n)));
    }
    CHECK(!encode(source, packed.first(2)));
    CHECK(!decode(packed.first(2), destination));
    CHECK(blocks == original_blocks);
    CHECK(out == original_out);
    CHECK(!mxfp8::scalar::dot(packed, packed.first(2)));
    CHECK(!mxfp8::avx2::dot(packed, packed.first(2)));

    CHECK(encode(source, packed));
    CHECK(blocks.front() == guard && blocks.back() == guard);
    CHECK(decode(packed, destination));
    CHECK(out.front() == -12345.0f && out.back() == -12345.0f);
    for (std::size_t i = 0; i < 3; ++i) {
        const auto expected = mxfp8::scalar::encode_block(source.subspan(i * 32).first<32>());
        CHECK(expected == packed[i]);
        test::Values reference;
        mxfp8::scalar::decode_block(expected, reference);
        test::compare(reference, destination.subspan(i * 32).first<32>());
    }
}
} // namespace

int main() {
    ::exercise(mxfp8::scalar::encode, mxfp8::scalar::decode);
    ::exercise(mxfp8::avx2::encode, mxfp8::avx2::decode);
    const std::span<const mxfp8::Block> empty;
    const std::span<const float> floats;
    CHECK(mxfp8::scalar::dot(empty, floats) == 0);
    CHECK(mxfp8::scalar::dot(empty, empty) == 0);
    CHECK(mxfp8::avx2::dot(empty, floats) == 0);
    CHECK(mxfp8::avx2::dot(empty, empty) == 0);
}
