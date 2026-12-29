// SPDX-License-Identifier: MIT
#include <varint_bitpack_simd.hpp>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string_view>
#include <vector>

namespace {
using namespace vbs;
using Block = std::array<std::uint32_t, 128>;
using Bytes = std::vector<std::uint8_t>;

#define CHECK(expr) do { if (!(expr)) { \
    std::cerr << "Check failed on line " << __LINE__ << " (" #expr ")\n"; \
    std::exit(1); \
} } while (false)

void test_bits() {
    for (unsigned start = 0; start < 8; ++start) {
        for (unsigned bits = 1; bits <= 57; ++bits) {
            const auto mask = (std::uint64_t{1} << bits) - 1;
            const auto value = mask & UINT64_C(0xb3d6e97452a179cf);
            const auto n = (start + bits + 7) / 8;
            Bytes storage(n, 0xff);
            BitWriter writer(storage);
            if (start) {
                CHECK(writer.write(1, start));
            }
            const auto before = storage;
            CHECK(!writer.write(mask + 1, bits));
            CHECK(writer.bits_written() == start && storage == before);
            CHECK(writer.write(value, bits));
            CHECK(writer.bits_written() == start + bits && writer.bytes_written() == n);
            const auto word = (value << start) | (start ? 1u : 0u);
            for (unsigned i = 0; i < n; ++i) {
                CHECK(storage[i] == static_cast<std::uint8_t>(word >> (8 * i)));
            }
            const auto after = storage;
            CHECK(!writer.write(0, 8));
            CHECK(storage == after && writer.bits_written() == start + bits);

            BitReader reader(storage);
            std::uint64_t x = 0;
            if (start) {
                CHECK(reader.read(start, x) && x == 1);
            }
            CHECK(reader.read(bits, x) && x == value);
            CHECK(!reader.read(8, x) && x == value && reader.bits_read() == start + bits);
            Bytes truncated(storage.begin(), storage.end() - 1);
            BitReader short_reader(truncated);
            if (start && !truncated.empty()) {
                CHECK(short_reader.read(start, x));
            }
            CHECK(!short_reader.read(bits, x));
        }
    }

    Bytes data(8, 0);
    BitWriter writer(data);
    BitReader reader(data);
    std::uint64_t out = 99;
    for (unsigned bits : {0u, 58u, 64u, ~0u}) {
        CHECK(!writer.write(0, bits) && writer.bits_written() == 0);
        CHECK(!reader.read(bits, out) && out == 99 && reader.bits_read() == 0);
    }
    CHECK(writer.write(127, 7));
    CHECK(writer.write((UINT64_C(1) << 57) - 1, 57));
    CHECK(data == Bytes(8, 0xff));
    CHECK(!writer.write(1, 1));
    CHECK(reader.read(57, out) && out == (UINT64_C(1) << 57) - 1);
    CHECK(reader.read(7, out) && out == 127);
    CHECK(!reader.read(1, out));
    CHECK(!BitWriter({}).write(0, 1));
    CHECK(!BitReader({}).read(1, out));
}

void test_varint() {
    static_assert(zigzag_encode(0) == 0 && zigzag_encode(-1) == 1 && zigzag_encode(1) == 2);
    static_assert(zigzag_encode(INT64_MIN) == UINT64_MAX);
    static_assert(zigzag_encode(INT64_MAX) == UINT64_MAX - 1);
    static_assert(zigzag_decode(UINT64_MAX) == INT64_MIN);
    static_assert(zigzag_decode(UINT64_MAX - 1) == INT64_MAX);

    const auto check_unsigned = [](std::uint64_t x) {
        auto n = varint_size(x);
        Bytes dst(n, 0x55);
        CHECK(!encode_varint_u64(x, std::span{dst}.first(n - 1)));
        CHECK(dst == Bytes(n, 0x55));
        CHECK(encode_varint_u64(x, dst) == n);
        std::uint64_t result = ~x;
        for (std::size_t i = 0; i < n; ++i) {
            CHECK(!decode_varint_u64(std::span{dst}.first(i), result) && result == ~x);
        }
        CHECK(decode_varint_u64(dst, result) == n && result == x);
        dst.push_back(42);
        CHECK(decode_varint_u64(dst, result) == n && result == x);
    };
    check_unsigned(0);
    check_unsigned(UINT64_MAX);
    for (unsigned bit = 0; bit < 64; ++bit) {
        check_unsigned((UINT64_C(1) << bit) - 1);
        check_unsigned(UINT64_C(1) << bit);
    }

    std::array<std::uint8_t, 10> buf{};
    CHECK(encode_varint_u64(127, buf) == 1 && buf[0] == 0x7f);
    CHECK(encode_varint_u64(128, buf) == 2 && buf[0] == 0x80 && buf[1] == 1);
    CHECK(encode_varint_u64(624485, buf) == 3);
    CHECK(buf[0] == 0xe5 && buf[1] == 0x8e && buf[2] == 0x26);
    CHECK(encode_varint_u64(UINT64_MAX, buf) == 10 && buf[9] == 1);
    CHECK(std::all_of(buf.begin(), buf.begin() + 9, [](auto b) { return b == 255; }));

    for (auto x : std::array<std::int64_t, 11>{
             INT64_MIN, INT64_MIN + 1, -129, -128, -1, 0, 1, 127, 128, INT64_MAX - 1, INT64_MAX}) {
        const auto n = encode_varint_i64(x, buf);
        CHECK(n == varint_size(zigzag_encode(x)));
        CHECK(!encode_varint_i64(x, std::span{buf}.first(n - 1)));
        std::int64_t y = ~x;
        CHECK(!decode_varint_i64(std::span{buf}.first(n - 1), y) && y == ~x);
        CHECK(decode_varint_i64(buf, y) == n && x == y);
    }

    const auto invalid = [](const Bytes& input) {
        std::uint64_t u = 7;
        std::int64_t i = -8;
        CHECK(!decode_varint_u64(input, u) && u == 7);
        CHECK(!decode_varint_i64(input, i) && i == -8);
    };
    invalid({});
    invalid({0x80});
    invalid({0x81, 0});
    invalid(Bytes(11, 0xff));
    for (unsigned len = 2; len <= 11; ++len) {
        Bytes overlong(len, 0x80);
        overlong.back() = 0;
        invalid(overlong);
    }
    for (auto byte : {2, 127, 128, 129, 255}) {
        Bytes overflow(10, 0xff);
        overflow.back() = static_cast<std::uint8_t>(byte);
        invalid(overflow);
    }
}

void test_delta() {
    using Signed = std::array<std::int32_t, 6>;
    using Unsigned = std::array<std::uint32_t, 6>;
    Signed decoded{};
    Unsigned deltas{};
    constexpr auto mono = DeltaMode::Monotonic;
    Signed sorted{INT32_MIN, INT32_MIN, -1, 0, 3, INT32_MAX};
    CHECK(delta_encode(sorted, deltas, mono, INT32_MIN));
    CHECK((deltas == Unsigned{0, 0, INT32_MAX, 1, 3, INT32_MAX - 3}));
    CHECK(delta_decode(deltas, decoded, mono, INT32_MIN) && decoded == sorted);
    CHECK(!delta_encode(sorted, deltas, mono));
    std::swap(sorted[3], sorted[4]);
    CHECK(!delta_encode(sorted, deltas, mono, INT32_MIN));

    const Signed extremes{0, -1, 1, INT32_MIN, INT32_MAX, INT32_MIN};
    CHECK(delta_encode(extremes, deltas));
    CHECK((deltas == Unsigned{0, 1, 4, UINT32_MAX - 1, 1, 2}));
    CHECK(delta_decode(deltas, decoded) && decoded == extremes);
    CHECK(delta_encode(extremes, deltas, DeltaMode::ZigZag, 123));
    CHECK(delta_decode(deltas, decoded, DeltaMode::ZigZag, 123) && decoded == extremes);

    deltas.fill(0);
    deltas[0] = UINT32_MAX;
    CHECK(delta_decode(deltas, decoded, mono, INT32_MIN) && decoded.front() == INT32_MAX);
    deltas[1] = 1;
    CHECK(!delta_decode(deltas, decoded, mono, INT32_MIN));
    CHECK(!delta_encode(sorted, std::span{deltas}.first(5)));
    CHECK(!delta_decode(deltas, std::span{decoded}.first(5)));
    CHECK(delta_encode({}, {}) && delta_decode({}, {}));
}

Block random_block(std::mt19937& rng, unsigned width) {
    const auto mask = static_cast<std::uint32_t>((UINT64_C(1) << width) - 1);
    Block input;
    for (auto& v : input) {
        v = static_cast<std::uint32_t>(rng()) & mask;
    }
    input[rng() % 128] = mask;
    return input;
}

// Independent bit-by-bit oracle including the final half-word group.
Bytes reference_pack(const Block& input, unsigned width) {
    Bytes bytes(width * 16, 0);
    for (unsigned i = 0; i < 128; ++i) {
        for (unsigned b = 0; b < width; ++b) {
            const unsigned bit = (i / 8) * width + b;
            const unsigned group = bit / 32;
            const unsigned stride = group < width / 2 ? 4 : 2;
            const unsigned byte = group * 32 + (i % 8) * stride + (bit % 32) / 8;
            bytes[byte] |= static_cast<std::uint8_t>(((input[i] >> b) & 1) << (bit % 8));
        }
    }
    return bytes;
}

void test_bitpack() {
    std::mt19937 rng(71);
    for (unsigned width = 0; width <= 32; ++width) {
        const auto input = random_block(rng, width);
        const auto expected = reference_pack(input, width);
        const auto n = expected.size();
        CHECK(BitPack128::bit_width(input) == width && BitPack128::packed_size(width) == n);
        for (auto backend : {Backend::Scalar, Backend::AVX2, Backend::Auto}) {
            unsigned actual = 99;
            Block decoded;
            decoded.fill(42);
            const auto pristine = decoded;
            Bytes bytes(n + 1, 0xcd);
            auto dst = std::span{bytes}.subspan(1); // Unaligned, no slack at the end.
            if (backend == Backend::AVX2 && !BitPack128::avx2_available()) {
                CHECK(!BitPack128::pack(input, dst, actual, backend));
                CHECK(!BitPack128::unpack(expected, width, decoded, backend));
                CHECK(actual == 99 && decoded == pristine);
                continue;
            }
            CHECK(!BitPack128::unpack(dst, 33, decoded, backend));
            CHECK(!BitPack128::unpack(dst, ~0u, decoded, backend));
            if (n) {
                CHECK(!BitPack128::pack(input, dst.first(n - 1), actual, backend));
                CHECK(!BitPack128::unpack(dst.first(n - 1), width, decoded, backend));
                CHECK(bytes == Bytes(n + 1, 0xcd) && actual == 99);
            } else {
                CHECK(BitPack128::pack(input, {}, actual, backend) && actual == 0);
                CHECK(BitPack128::unpack({}, 0, decoded, backend) && decoded == input);
                decoded = pristine;
            }
            CHECK(decoded == pristine);
            CHECK(BitPack128::pack(input, dst, actual, backend) && actual == width);
            CHECK(bytes[0] == 0xcd && std::equal(dst.begin(), dst.end(), expected.begin()));
            CHECK(BitPack128::unpack(dst, width, decoded, backend) && decoded == input);

            auto offsets = input;
            offsets.front() = 0;
            offsets.back() = static_cast<std::uint32_t>((UINT64_C(1) << width) - 1);
            const auto base = UINT32_MAX - offsets.back();
            Block ids;
            for (unsigned i = 0; i < ids.size(); ++i) {
                ids[i] = base + offsets[i];
            }
            BitPack128::Frame frame{17, 88};
            if (n) {
                CHECK(!BitPack128::pack_frame(ids, dst.first(n - 1), frame, backend));
                CHECK(frame.base == 17 && frame.width == 88);
            }
            CHECK(BitPack128::pack_frame(ids, dst, frame, backend));
            CHECK(frame.base == base && frame.width == width);
            const auto packed_offsets = reference_pack(offsets, width);
            CHECK(std::equal(dst.begin(), dst.end(), packed_offsets.begin()));
            CHECK(BitPack128::unpack_frame(dst, frame, decoded, backend) && decoded == ids);
            if (n) {
                ++frame.base;
                CHECK(!BitPack128::unpack_frame(dst, frame, decoded, backend));
                CHECK(decoded == ids);
            }
        }
    }
    std::cout << "AVX2 available = " << BitPack128::avx2_available() << '\n';
}

Bytes check_tokens(std::span<const std::int32_t> tokens) {
    Bytes encoded(token_bound(tokens.size()));
    const auto size = encode_tokens(tokens, encoded);
    CHECK(size != 0 && size <= encoded.size());
    encoded.resize(size);
    Bytes exact(size);
    CHECK(encode_tokens(tokens, exact) == size && exact == encoded);
    CHECK(!encode_tokens(tokens, std::span{exact}.first(size - 1)));

    std::vector<std::int32_t> restored(tokens.size());
    CHECK(decode_tokens(encoded, restored));
    CHECK(std::equal(restored.begin(), restored.end(), tokens.begin()));
    for (std::size_t cut = 0; cut < size; ++cut) {
        CHECK(!decode_tokens(std::span{encoded}.first(cut), restored));
    }
    encoded.push_back(0);
    CHECK(!decode_tokens(encoded, restored));
    encoded.pop_back();
    restored.push_back(0);
    CHECK(!decode_tokens(encoded, restored));
    return encoded;
}

void test_tokens() {
    CHECK(token_bound(std::numeric_limits<std::size_t>::max()) == 0);
    CHECK(check_tokens({}) == Bytes{0});
    CHECK(check_tokens(std::array<std::int32_t, 1>{-1}) == Bytes({1, 0, 1}));
    CHECK(check_tokens(std::array<std::int32_t, 3>{3, 1, 2}) == Bytes({3, 2, 2, 0x12}));
    std::vector<std::int32_t> values(128, INT32_MIN);
    CHECK(check_tokens(values) == Bytes({0x80, 1, 0, 0xff, 0xff, 0xff, 0xff, 0xf}));
    for (int i = 0; i < 128; ++i) {
        values[static_cast<unsigned>(i)] = -77 + i * 3;
    }
    CHECK(check_tokens(values)[2] == 0x42); // Sorted, two-bit gaps.
    values[10] -= 4;
    CHECK(check_tokens(values)[2] == 0x84); // Signed deltas up to +7.
    values.assign(128, INT32_MAX);
    values[7] -= 1;
    CHECK(check_tokens(values)[2] == 1); // Frame.
    std::mt19937 rng(113);
    for (unsigned size : {2u, 7u, 31u, 127u, 128u, 129u, 255u, 256u, 257u, 511u}) {
        values.resize(size);
        for (auto& x : values) {
            x = static_cast<std::int32_t>(rng());
        }
        values.front() = INT32_MIN;
        values.back() = INT32_MAX;
        check_tokens(values);
    }
    const auto malformed = [](const Bytes& src) {
        std::array<std::int32_t, 1> out{};
        CHECK(!decode_tokens(src, out));
    };
    malformed({1, 33, 0});
    malformed({1, 0xc0, 0});
    malformed({1, 0, 0x80, 0});
    malformed({1, 0, 0x80, 0x80, 0x80, 0x80, 0x10}); // Base > INT32_MAX.
    malformed({1, 1, 0, 2}); // Nonzero padding.
    malformed({1, 0x81, 0, 1}); // First delta must be zero.
    malformed({1, 1, 0xfe, 0xff, 0xff, 0xff, 0xf, 1}); // Frame overflow.
    std::array<std::int32_t, 2> out{};
    CHECK(!decode_tokens(Bytes{2, 0x41, 0xfe, 0xff, 0xff, 0xff, 0xf, 2}, out));
}

void fuzz() {
    std::mt19937 rng(98247);
    const auto second = BitPack128::avx2_available() ? Backend::AVX2 : Backend::Auto;
    for (unsigned iter = 0; iter < 10000; ++iter) {
        const auto width = static_cast<unsigned>(rng() % 33);
        const Block input = random_block(rng, width);
        std::array<std::uint8_t, 512> scalar{};
        std::array<std::uint8_t, 512> other{};
        unsigned a = 99, b = 99;
        CHECK(BitPack128::pack(input, scalar, a, Backend::Scalar));
        CHECK(BitPack128::pack(input, other, b, second));
        CHECK(a == width && b == width && scalar == other);
        Block output{};
        CHECK(BitPack128::unpack(other, b, output, Backend::Scalar) && output == input);
        output.fill(1234);
        CHECK(BitPack128::unpack(scalar, a, output, second) && output == input);

        std::array<std::int32_t, 128> ids, restored;
        for (unsigned i = 0; i < ids.size(); ++i) {
            ids[i] = static_cast<std::int32_t>(zigzag_decode(input[i]));
        }
        const std::size_t count = iter % 2 ? 128 : 1 + rng() % 127;
        auto dest = std::span{restored}.first(count);
        std::array<std::uint8_t, 528> encoded;
        const auto n = encode_tokens(std::span{ids}.first(count), encoded);
        CHECK(n && decode_tokens(std::span{encoded}.first(n), dest));
        CHECK(std::equal(dest.begin(), dest.end(), ids.begin()));
        // Mutations may be valid. Both outcomes must stay inside the spans.
        encoded[rng() % n] ^= static_cast<std::uint8_t>(1u << (rng() % 8));
        (void)decode_tokens(std::span{encoded}.first(n), dest);
    }
    std::cout << "10000 randomized blocks passed\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        return 2;
    }
    const std::string_view suite(argv[1]);
    if (suite == "bits") test_bits();
    else if (suite == "varint") test_varint();
    else if (suite == "delta") test_delta();
    else if (suite == "bitpack") test_bitpack();
    else if (suite == "tokens") test_tokens();
    else if (suite == "fuzz") fuzz();
    else return 2;
}
