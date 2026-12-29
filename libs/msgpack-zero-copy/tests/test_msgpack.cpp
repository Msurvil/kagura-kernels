// SPDX-License-Identifier: MIT
#include <msgpack/msgpack.hpp>
#include "check.hpp"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <string>

namespace {

using namespace msgpack;
using Buffer = std::vector<std::byte>;

Buffer wire(std::initializer_list<unsigned> bytes) {
    Buffer result;
    for (auto byte : bytes) {
        CHECK(byte <= 255);
        result.push_back(static_cast<std::byte>(byte));
    }
    return result;
}

// Compare independent wire bytes on both backends, including an unaligned
// destination and a one-byte-short buffer that must stay untouched.
template<class Write>
void check_write(const Buffer& expected, Write write) {
    Buffer output = wire({0x42});
    MsgPackWriter append(output);
    OK(write(append));
    CHECK(output.front() == std::byte{0x42});
    CHECK(append.size() == expected.size());
    CHECK(std::ranges::equal(append.written(), expected));

    Buffer storage(expected.size() + 2, std::byte{0x55});
    auto space = std::span(storage).subspan(1, expected.size());
    MsgPackWriter short_writer(space.first(expected.size() - 1));
    CHECK(write(short_writer) == ErrorCode::BufferTooSmall);
    CHECK(short_writer.size() == 0);
    CHECK(std::ranges::all_of(storage, [](auto b) { return b == std::byte{0x55}; }));

    MsgPackWriter exact(space);
    OK(write(exact));
    CHECK(exact.size() == expected.size());
    CHECK(std::ranges::equal(exact.written(), expected));
    CHECK(exact.write_nil() == ErrorCode::BufferTooSmall);
    CHECK(storage.front() == std::byte{0x55} && storage.back() == std::byte{0x55});
}

void check_skip(Bytes input) {
    MsgPackReader reader(input);
    OK(reader.skip_value());
    CHECK(reader.at_end() && reader.depth() == 0);
    CHECK(reader.skip_value() == ErrorCode::UnexpectedEnd);
    CHECK(reader.position() == input.size());
    MsgPackReader cut(input.first(input.size() - 1));
    CHECK(cut.skip_value() == ErrorCode::UnexpectedEnd);
    CHECK(cut.position() == 0 && cut.depth() == 0);
}

void test_integers() {
    const auto positive = [](std::uint64_t value, const Buffer& expected) {
        check_write(expected, [=](auto& w) { return w.write_uint(value); });
        check_skip(expected);
        std::uint64_t u = 0;
        MsgPackReader reader(expected);
        Type kind{};
        OK(reader.peek_type(kind));
        CHECK(kind == Type::UInt && reader.position() == 0);
        OK(reader.read_uint(u));
        CHECK(u == value && reader.at_end());
        MsgPackReader signed_reader(expected);
        std::int64_t i = -1;
        if (value <= INT64_MAX) {
            check_write(expected, [=](auto& w) { return w.write_int(static_cast<std::int64_t>(value)); });
            OK(signed_reader.read_int(i));
            CHECK(i == static_cast<std::int64_t>(value) && signed_reader.at_end());
        } else {
            CHECK(signed_reader.read_int(i) == ErrorCode::IntegerOutOfRange);
            CHECK(i == -1 && signed_reader.position() == 0);
        }
    };
    positive(0, wire({0}));
    positive(127, wire({0x7f}));
    positive(128, wire({0xcc, 0x80}));
    positive(255, wire({0xcc, 0xff}));
    positive(256, wire({0xcd, 1, 0}));
    positive(65535, wire({0xcd, 0xff, 0xff}));
    positive(65536, wire({0xce, 0, 1, 0, 0}));
    positive(UINT32_MAX, wire({0xce, 0xff, 0xff, 0xff, 0xff}));
    positive(UINT64_C(1) << 32, wire({0xcf, 0, 0, 0, 1, 0, 0, 0, 0}));
    positive(UINT64_C(0x0123456789abcdef), wire({0xcf, 1, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef}));
    positive(INT64_MAX, wire({0xcf, 0x7f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff}));
    positive(UINT64_C(1) << 63, wire({0xcf, 0x80, 0, 0, 0, 0, 0, 0, 0}));
    positive(UINT64_MAX, wire({0xcf, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff}));

    const auto negative = [](std::int64_t value, const Buffer& expected) {
        check_write(expected, [=](auto& w) { return w.write_int(value); });
        check_skip(expected);
        MsgPackReader reader(expected);
        std::uint64_t u = 99;
        CHECK(reader.read_uint(u) == ErrorCode::IntegerOutOfRange);
        CHECK(u == 99 && reader.position() == 0);
        std::int64_t i = 0;
        OK(reader.read_int(i));
        CHECK(i == value && reader.at_end());
    };
    negative(-1, wire({0xff}));
    negative(-32, wire({0xe0}));
    negative(-33, wire({0xd0, 0xdf}));
    negative(INT8_MIN, wire({0xd0, 0x80}));
    negative(-129, wire({0xd1, 0xff, 0x7f}));
    negative(INT16_MIN, wire({0xd1, 0x80, 0}));
    negative(-32769, wire({0xd2, 0xff, 0xff, 0x7f, 0xff}));
    negative(INT32_MIN, wire({0xd2, 0x80, 0, 0, 0}));
    negative(-2147483649LL, wire({0xd3, 0xff, 0xff, 0xff, 0xff, 0x7f, 0xff, 0xff, 0xff}));
    negative(INT64_MIN, wire({0xd3, 0x80, 0, 0, 0, 0, 0, 0, 0}));

    // Positive values are also legal in the signed formats.
    const auto signed_wire = wire({0xd0, 127, 0xd1, 0x7f, 0xff, 0xd2, 0x7f, 0xff, 0xff, 0xff,
                                   0xd3, 0x7f, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff});
    MsgPackReader r(signed_wire);
    for (auto value : std::array<std::uint64_t, 4>{INT8_MAX, INT16_MAX, INT32_MAX, INT64_MAX}) {
        std::uint64_t n = 0;
        OK(r.read_uint(n));
        CHECK(n == value);
    }
    CHECK(r.at_end());
}

void test_scalars() {
    check_write(wire({0xc0}), [](auto& w) { return w.write_nil(); });
    check_write(wire({0xc2}), [](auto& w) { return w.write_bool(false); });
    check_write(wire({0xc3}), [](auto& w) { return w.write_bool(true); });
    const auto data = wire({0xc0, 0xc2, 0xc3});
    MsgPackReader reader(data);
    bool value = true;
    CHECK(reader.read_bool(value) == ErrorCode::TypeMismatch);
    CHECK(value && reader.position() == 0);
    OK(reader.read_nil());
    OK(reader.read_bool(value));
    CHECK(!value);
    OK(reader.read_bool(value));
    CHECK(value && reader.at_end());

    const auto f32 = [](std::uint32_t bits, const Buffer& expected) {
        check_write(expected, [=](auto& w) { return w.write_float(std::bit_cast<float>(bits)); });
        check_skip(expected);
        MsgPackReader r(expected);
        float f = 0;
        OK(r.read_float(f));
        CHECK(std::bit_cast<std::uint32_t>(f) == bits && r.at_end());
    };
    f32(0x3fc00000, wire({0xca, 0x3f, 0xc0, 0, 0}));
    f32(0x80000000, wire({0xca, 0x80, 0, 0, 0}));
    f32(0x7fc01234, wire({0xca, 0x7f, 0xc0, 0x12, 0x34}));
    const auto f64 = [](std::uint64_t bits, const Buffer& expected) {
        check_write(expected, [=](auto& w) { return w.write_double(std::bit_cast<double>(bits)); });
        check_skip(expected);
        MsgPackReader r(expected);
        double d = 0;
        OK(r.read_double(d));
        CHECK(std::bit_cast<std::uint64_t>(d) == bits && r.at_end());
    };
    f64(UINT64_C(0xc004000000000000), wire({0xcb, 0xc0, 4, 0, 0, 0, 0, 0, 0}));
    f64(UINT64_C(0x7ff0000000000000), wire({0xcb, 0x7f, 0xf0, 0, 0, 0, 0, 0, 0}));
    f64(UINT64_C(0x7ff8000000001234), wire({0xcb, 0x7f, 0xf8, 0, 0, 0, 0, 0x12, 0x34}));
}

void payload(Type type, std::size_t n, Buffer expected) {
    const std::size_t offset = expected.size();
    std::string src(n, 'x');
    if (n != 0) src[n / 2] = '\0';
    const auto bytes = std::as_bytes(std::span(src));
    expected.insert(expected.end(), bytes.begin(), bytes.end());
    MsgPackReader reader(expected);
    if (type == Type::String) {
        check_write(expected, [&](auto& w) { return w.write_string(src); });
        std::string_view view;
        OK(reader.read_string(view));
        CHECK(view == src);
        CHECK(view.data() == reinterpret_cast<const char*>(expected.data() + offset));
    } else {
        Bytes view;
        if (type == Type::Binary) {
            check_write(expected, [&](auto& w) { return w.write_bin(bytes); });
            OK(reader.read_bin(view));
        } else {
            check_write(expected, [&](auto& w) { return w.write_ext(-1, bytes); });
            Extension ext{};
            OK(reader.read_ext(ext));
            CHECK(ext.type == -1);
            view = ext.data;
        }
        CHECK(std::ranges::equal(view, bytes));
        CHECK(view.data() == expected.data() + offset);
    }
    CHECK(reader.at_end());
    check_skip(expected);
}

void test_payloads() {
    payload(Type::String, 0, wire({0xa0}));
    payload(Type::String, 31, wire({0xbf}));
    payload(Type::String, 32, wire({0xd9, 32}));
    payload(Type::String, 255, wire({0xd9, 255}));
    payload(Type::String, 256, wire({0xda, 1, 0}));
    payload(Type::String, 65535, wire({0xda, 255, 255}));
    payload(Type::String, 65536, wire({0xdb, 0, 1, 0, 0}));
    payload(Type::Binary, 0, wire({0xc4, 0}));
    payload(Type::Binary, 1, wire({0xc4, 1}));
    payload(Type::Binary, 255, wire({0xc4, 255}));
    payload(Type::Binary, 256, wire({0xc5, 1, 0}));
    payload(Type::Binary, 65535, wire({0xc5, 255, 255}));
    payload(Type::Binary, 65536, wire({0xc6, 0, 1, 0, 0}));
    payload(Type::Ext, 0, wire({0xc7, 0, 255}));
    payload(Type::Ext, 1, wire({0xd4, 255}));
    payload(Type::Ext, 2, wire({0xd5, 255}));
    payload(Type::Ext, 3, wire({0xc7, 3, 255}));
    payload(Type::Ext, 4, wire({0xd6, 255}));
    payload(Type::Ext, 8, wire({0xd7, 255}));
    payload(Type::Ext, 16, wire({0xd8, 255}));
    payload(Type::Ext, 17, wire({0xc7, 17, 255}));
    payload(Type::Ext, 255, wire({0xc7, 255, 255}));
    payload(Type::Ext, 256, wire({0xc8, 1, 0, 255}));
    payload(Type::Ext, 65535, wire({0xc8, 255, 255, 255}));
    payload(Type::Ext, 65536, wire({0xc9, 0, 1, 0, 0, 255}));
}

void test_containers() {
    for (const bool map : {false, true}) {
        const auto test = [map](std::uint32_t count, Buffer expected) {
            check_write(expected, [=](auto& w) {
                return map ? w.write_map_header(count) : w.write_array_header(count);
            });
            const auto n = count * (map ? 2u : 1u);
            expected.insert(expected.end(), n, std::byte{0xc0});
            check_skip(expected);
            MsgPackReader reader(expected);
            std::uint32_t decoded = UINT32_MAX;
            OK(map ? reader.read_map_header(decoded) : reader.read_array_header(decoded));
            CHECK(decoded == count && reader.remaining() == n);
            CHECK(reader.depth() == (count == 0 ? 0u : 1u));
            for (std::uint32_t i = 0; i < n; ++i) OK(reader.read_nil());
            CHECK(reader.at_end() && reader.depth() == 0);
        };
        test(0, wire({map ? 0x80u : 0x90u}));
        test(15, wire({map ? 0x8fu : 0x9fu}));
        test(16, wire({map ? 0xdeu : 0xdcu, 0, 16}));
        test(65535, wire({map ? 0xdeu : 0xdcu, 255, 255}));
        test(65536, wire({map ? 0xdfu : 0xddu, 0, 1, 0, 0}));
    }
    Buffer data;
    MsgPackWriter w(data);
    CHECK(w.write_map_header(UINT64_C(1) << 32) == ErrorCode::LengthOverflow);
    CHECK(w.write_array_header(UINT64_MAX) == ErrorCode::LengthOverflow);
    CHECK(data.empty());
    OK(w.write_map_header(UINT32_MAX));
    OK(w.write_array_header(UINT32_MAX));
    CHECK(data == wire({0xdf, 255, 255, 255, 255, 0xdd, 255, 255, 255, 255}));
}

void test_rpc() {
    // A request followed by a response in a stream.
    Buffer frames;
    MsgPackWriter writer(frames);
    const auto tokens = wire({1, 0, 0, 0, 0x34, 0x12, 0, 0});
    OK(writer.write_map_header(4));
    OK(writer.write_string("id"));
    OK(writer.write_uint(123456));
    OK(writer.write_string("method"));
    OK(writer.write_string("infer"));
    OK(writer.write_string("options"));
    OK(writer.write_map_header(2));
    OK(writer.write_string("sampling"));
    OK(writer.write_array_header(2));
    OK(writer.write_float(0.625f));
    OK(writer.write_bool(true));
    OK(writer.write_string("adapter"));
    OK(writer.write_nil());
    OK(writer.write_string("batch"));
    OK(writer.write_array_header(1));
    OK(writer.write_bin(tokens));
    const auto boundary = writer.size();

    OK(writer.write_map_header(2));
    OK(writer.write_string("id"));
    OK(writer.write_uint(123456));
    OK(writer.write_string("outputs"));
    OK(writer.write_array_header(1));
    OK(writer.write_map_header(2));
    OK(writer.write_string("tokens"));
    OK(writer.write_ext(7, tokens));
    OK(writer.write_string("score"));
    OK(writer.write_double(-0.375));

    MsgPackReader reader(frames);
    const auto key = [&](std::string_view expected) {
        std::string_view value;
        OK(reader.read_string(value));
        CHECK(value == expected);
    };
    const auto id = [&] {
        key("id");
        std::uint64_t value = 0;
        OK(reader.read_uint(value));
        CHECK(value == 123456);
    };
    std::uint32_t n = 0;
    OK(reader.read_map_header(n));
    CHECK(n == 4);
    id();
    key("method");
    key("infer");
    key("options");
    OK(reader.skip_value());
    CHECK(reader.depth() == 1);
    key("batch");
    OK(reader.read_array_header(n));
    CHECK(n == 1 && reader.depth() == 2);
    Bytes view;
    OK(reader.read_bin(view));
    CHECK(std::ranges::equal(view, tokens));
    CHECK(reader.position() == boundary && reader.depth() == 0);

    OK(reader.read_map_header(n));
    CHECK(n == 2);
    id();
    key("outputs");
    OK(reader.read_array_header(n));
    CHECK(n == 1);
    OK(reader.read_map_header(n));
    CHECK(n == 2);
    key("tokens");
    Extension ext{};
    OK(reader.read_ext(ext));
    CHECK(ext.type == 7 && std::ranges::equal(ext.data, tokens));
    key("score");
    double score = 0;
    OK(reader.read_double(score));
    CHECK(score == -0.375 && reader.depth() == 0 && reader.at_end());

    MsgPackReader skip(frames);
    OK(skip.skip_value());
    CHECK(skip.position() == boundary);
    OK(skip.skip_value());
    CHECK(skip.at_end());

    for (const auto frame : {Bytes(frames).first(boundary), Bytes(frames).subspan(boundary)}) {
        for (std::size_t i = 0; i < frame.size(); ++i) {
            MsgPackReader truncated(frame.first(i));
            CHECK(truncated.skip_value() == ErrorCode::UnexpectedEnd);
            CHECK(truncated.position() == 0 && truncated.depth() == 0);
        }
    }
}

void test_bad_input() {
    MsgPackReader empty(Bytes{});
    Type type = Type::Bool;
    CHECK(empty.peek_type(type) == ErrorCode::UnexpectedEnd && type == Type::Bool);
    CHECK(empty.skip_value() == ErrorCode::UnexpectedEnd);

    for (const auto tag : {0xdbu, 0xc6u, 0xc9u, 0xddu, 0xdfu}) {
        const auto data = wire({tag, 255, 255, 255, 255, 0, 0});
        MsgPackReader huge(data);
        CHECK(huge.skip_value() == ErrorCode::UnexpectedEnd);
        CHECK(huge.position() == 0);
        std::uint32_t count = 7;
        if (tag == 0xdf) CHECK(huge.read_map_header(count) == ErrorCode::UnexpectedEnd);
        if (tag == 0xdd) CHECK(huge.read_array_header(count) == ErrorCode::UnexpectedEnd);
        CHECK(count == 7 && huge.position() == 0);
    }
    // A 32-bit multiplication of this map count by two would wrap to zero.
    for (const auto& data : {wire({0xdf, 0x80, 0, 0, 0}), wire({0xc7, 0}), wire({0xd8}),
                             wire({0xca, 1, 2, 3}), wire({0xcf, 1}), wire({0xce, 1, 2}),
                             wire({0xda, 1}), wire({0x81, 0}), wire({0xc5, 0, 2, 3})}) {
        MsgPackReader reader(data);
        CHECK(reader.skip_value() == ErrorCode::UnexpectedEnd);
        CHECK(reader.position() == 0);
    }
    const auto malformed = wire({0x92, 0x92, 0x91, 0xc0, 0xc1, 1});
    MsgPackReader r(malformed);
    CHECK(r.skip_value() == ErrorCode::InvalidTag && r.position() == 0);
    std::uint32_t n = 0;
    OK(r.read_array_header(n));
    CHECK(r.skip_value() == ErrorCode::InvalidTag);
    CHECK(r.depth() == 1 && r.position() == 1);
    CHECK(r.read_nil() == ErrorCode::TypeMismatch);
    CHECK(r.depth() == 1 && r.position() == 1);
    OK(r.read_array_header(n));
    OK(r.skip_value());
    CHECK(r.depth() == 2 && r.position() == 4);
    CHECK(r.peek_type(type) == ErrorCode::InvalidTag && type == Type::Bool);
    CHECK(r.read_nil() == ErrorCode::InvalidTag && r.position() == 4);

    // No child may consume the last byte needed for its parent's sibling.
    const auto impossible = wire({0x92, 0x91, 0xa1, 'x'});
    MsgPackReader nested(impossible);
    OK(nested.read_array_header(n));
    OK(nested.read_array_header(n));
    std::string_view value = "unchanged";
    CHECK(nested.read_string(value) == ErrorCode::UnexpectedEnd);
    CHECK(value == "unchanged" && nested.position() == 2 && nested.depth() == 2);
}

void test_depth() {
    constexpr auto limit = MsgPackReader::max_depth;
    Buffer exact(limit, std::byte{0x91});
    exact.push_back(std::byte{0xc0});
    check_skip(exact);
    MsgPackReader r(exact);
    std::uint32_t n = 0;
    for (std::size_t i = 1; i <= limit; ++i) {
        OK(r.read_array_header(n));
        CHECK(n == 1 && r.depth() == i);
    }
    OK(r.read_nil());
    CHECK(r.depth() == 0 && r.at_end());

    Buffer deep(100000, std::byte{0x91});
    deep.push_back(std::byte{0xc0});
    MsgPackReader capped(deep, 100000);
    CHECK(capped.skip_value() == ErrorCode::DepthLimitExceeded);
    CHECK(capped.position() == 0 && capped.depth() == 0);
    for (std::size_t i = 0; i < limit; ++i) OK(capped.read_array_header(n));
    CHECK(capped.read_array_header(n) == ErrorCode::DepthLimitExceeded);
    CHECK(capped.skip_value() == ErrorCode::DepthLimitExceeded);
    CHECK(capped.position() == limit && capped.depth() == limit);

    const auto maps = wire({0x81, 1, 0x80});
    MsgPackReader one(maps, 1);
    OK(one.read_map_header(n));
    OK(one.skip_value());
    CHECK(one.skip_value() == ErrorCode::DepthLimitExceeded);
    CHECK(one.read_map_header(n) == ErrorCode::DepthLimitExceeded);
    CHECK(one.depth() == 1 && one.position() == 2);
    check_skip(maps);
    const auto scalar = wire({42, 0x90});
    MsgPackReader flat(scalar, 0);
    OK(flat.skip_value());
    CHECK(flat.skip_value() == ErrorCode::DepthLimitExceeded);
}

void test_aliasing() {
    auto bytes = wire({1, 2, 3, 4, 5, 6});
    MsgPackWriter fixed{std::span(bytes)};
    OK(fixed.write_bin(Bytes(bytes).first(4)));
    CHECK(bytes == wire({0xc4, 4, 1, 2, 3, 4}));

    Buffer data(8, std::byte{0xa5});
    data.resize(data.capacity(), std::byte{0xa5});
    const auto old = data.size();
    MsgPackWriter append(data);
    OK(append.write_bin(Bytes(data).subspan(1)));
    MsgPackReader reader(append.written());
    Bytes payload;
    OK(reader.read_bin(payload));
    CHECK(payload.size() == old - 1 && reader.at_end());
    CHECK(std::ranges::all_of(payload, [](auto b) { return b == std::byte{0xa5}; }));
}

} // namespace

int main() {
    test_integers();
    test_scalars();
    test_payloads();
    test_containers();
    test_rpc();
    test_bad_input();
    test_depth();
    test_aliasing();
    std::cout << "Codec checks passed\n";
}
