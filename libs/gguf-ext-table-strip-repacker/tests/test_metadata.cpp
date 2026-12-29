#include "harness.hpp"

#include <limits>

namespace {

using namespace gguf;
using test::Memory;

template<class T>
void roundtrip(Type type, T value, std::endian order) {
    Memory file;
    Encoder w(file, order);
    w.header(0, 1);
    w.key("test", type);
    w.scalar(value);
    w.pad_to(32);
    const auto header = inspect(file);
    CHECK(header.order == order && header.tensor_count == 0 && header.metadata_count == 1);
    CHECK(header.tensor_table == 40 + sizeof(T));
    CHECK(header.alignment == 32 && header.data_offset == 64);
    Decoder cursor(file, order, 24);
    std::array<char, 4> key;
    const auto field = cursor.metadata(key);
    CHECK(field.key == "test" && field.type == type);
    CHECK(field.value.offset == 40 && field.value.size == sizeof(T));
    Decoder d(file, order, field.value);
    const auto parsed = d.scalar<T>();
    CHECK(std::memcmp(&parsed, &value, sizeof(T)) == 0);
    CHECK(d.remaining() == 0);
    test::rejects([&]{ d.scalar<T>(); });
}

void arrays(std::endian order) {
    Memory file;
    Encoder w(file, order);
    w.header(0, 2);
    const std::string name(max_key_bytes, 'a');
    w.key(name, Type::string);
    w.string(std::string_view("one\0two", 7));
    w.key("tree", Type::array);
    w.array(Type::array, 3);
    w.array(Type::boolean, 2);
    w.scalar(false);
    w.scalar(true);
    w.array(Type::array, 1);
    w.array(Type::string, 3);
    w.string("");
    w.string(std::string(32768, 'Z'));
    w.string("last");
    w.array(Type::i64, 0);
    w.pad_to(32);
    const auto h = inspect(file);
    std::array<char, max_key_bytes> buffer;
    Decoder cursor(file, order, 24);
    const auto text = cursor.metadata(buffer);
    CHECK(text.key == name);
    CHECK(file.text(Decoder(file, order, text.value).string()) == std::string_view("one\0two", 7));
    const auto tree = cursor.metadata(buffer);
    CHECK(tree.key == "tree" && cursor.position() == h.tensor_table);
    Decoder d(file, order, tree.value);
    auto a = d.array();
    CHECK(a.element == Type::array && a.count == 3);
    a = d.array();
    CHECK(a.element == Type::boolean && a.count == 2);
    CHECK(!d.scalar<bool>() && d.scalar<bool>());
    CHECK(d.array().count == 1);
    a = d.array();
    CHECK(a.element == Type::string && a.count == 3);
    CHECK(d.string().size == 0);
    CHECK(file.text(d.string()) == std::string(32768, 'Z'));
    CHECK(file.text(d.string()) == "last");
    CHECK(d.array().count == 0 && d.remaining() == 0);
    Memory output;
    Repacker().repack(file, output, {});
    CHECK(output.data == file.data);
}

} // namespace

int main() {
    constexpr auto nan = std::bit_cast<float>(std::uint32_t{0x7fc32123});
    constexpr auto negative_zero = std::bit_cast<double>(std::uint64_t{1} << 63);
    for (auto order : {std::endian::little, std::endian::big}) {
        roundtrip<std::uint8_t>(Type::u8, 254, order);
        roundtrip<std::int8_t>(Type::i8, -128, order);
        roundtrip<std::uint16_t>(Type::u16, 65535, order);
        roundtrip<std::int16_t>(Type::i16, -32000, order);
        roundtrip<std::uint32_t>(Type::u32, 0x98765432, order);
        roundtrip<std::int32_t>(Type::i32, -123456789, order);
        roundtrip<std::uint64_t>(Type::u64, UINT64_MAX, order);
        roundtrip<std::int64_t>(Type::i64, INT64_MIN, order);
        roundtrip(Type::f32, nan, order);
        roundtrip(Type::f64, negative_zero, order);
        roundtrip(Type::boolean, true, order);
        arrays(order);
    }
}
