// SPDX-License-Identifier: MIT
#include "check.hpp"
#include "fixture.hpp"

#include <gguf/planner.hpp>
#include <limits>

using namespace gguf;
using fixture::Writer;
using enum ErrorCode;
using u64 = std::uint64_t;
constexpr u64 largest = (std::numeric_limits<u64>::max)();

namespace {

void expect(std::span<const std::byte> bytes, ErrorCode code, Limits limits = {}) {
    const auto result = parse(bytes, limits);
    if (result.error.code != code)
        std::fprintf(stderr, "size %zu, expected error %u, got %u at %llu\n", bytes.size(),
                     static_cast<unsigned>(code), static_cast<unsigned>(result.error.code),
                     static_cast<unsigned long long>(result.error.offset));
    CHECK(!result && result.error.code == code);
    CHECK(result.error.offset <= bytes.size() && !result.error.message.empty());
    CHECK(result.value.metadata().empty() && result.value.tensors().empty());
}

template<class T>
void scalars(ValueType type, T a, T b, std::endian order) {
    Writer w(32, order);
    w.scalar("one", type, a);
    w.key("pair", ValueType::array);
    w.elements(type, 2);
    w.put(a);
    w.put(b);
    w.finish();
    const auto result = parse(w.bytes);
    CHECK(result && result.value.alignment() == 32);
    const auto* scalar = result.value.find_metadata("one");
    CHECK(scalar && scalar->type() == type && scalar->as<T>() == a);
    CHECK(!scalar->array() && !scalar->as<std::string_view>());
    const auto* pair = result.value.find_metadata("pair");
    CHECK(pair && !pair->as<T>());
    auto view = pair->array();
    CHECK(view && view->element_type() == type && view->remaining() == 2);
    CHECK(view->next()->as<T>() == a);
    CHECK(view->next()->as<T>() == b);
    CHECK(!view->next() && view->remaining() == 0);
}

void all_types(std::endian order) {
    scalars<std::uint8_t>(ValueType::u8, 250, 0, order);
    scalars<std::int8_t>(ValueType::i8, -128, 42, order);
    scalars<std::uint16_t>(ValueType::u16, 65535, 12, order);
    scalars<std::int16_t>(ValueType::i16, -2049, 15, order);
    scalars<std::uint32_t>(ValueType::u32, 4000000000u, 1, order);
    scalars<std::int32_t>(ValueType::i32, -12345678, 7, order);
    scalars<std::uint64_t>(ValueType::u64, largest, 0, order);
    scalars<std::int64_t>(ValueType::i64, -1234567891011LL, 0, order);
    scalars<float>(ValueType::f32, -1.25f, 4.5f, order);
    scalars<double>(ValueType::f64, 1025.125, -3.75, order);
    scalars<bool>(ValueType::boolean, true, false, order);

    const auto w = fixture::sample(order);
    auto unaligned = w.bytes;
    unaligned.insert(unaligned.begin(), std::byte{});
    const auto shifted = parse(std::span(unaligned).subspan(1));
    CHECK(shifted && shifted.value.data_offset() == w.data_offset);
    CHECK(shifted.value.find_tensor("iq1")->byte_size == 100);
    const auto result = parse(w.bytes);
    CHECK(result);
    const auto& index = result.value;
    CHECK(index.version() == 3 && index.byte_order() == order);
    CHECK(index.alignment() == 128 && index.data_offset() == w.data_offset);
    CHECK(index.metadata().size() == 4 && index.tensors().size() == 7);
    CHECK(!index.find_tensor("missing") && !index.find_metadata("missing"));

    const auto* start = reinterpret_cast<const char*>(w.bytes.data());
    const auto& model = index.metadata()[1];
    CHECK(model.key.data() == start + model.info_offset + 8);
    const auto text = model.value.as<std::string_view>();
    CHECK(text == "sample" && text->data() == start + model.info_offset + 8 + 5 + 4 + 8);
    auto tokens = index.find_metadata("tokens")->array();
    CHECK(tokens->next()->as<std::string_view>() == "alpha");
    CHECK(tokens->next()->as<std::string_view>() == "");
    CHECK(tokens->next()->as<std::string_view>() == "beta");
    CHECK(!tokens->next());
    auto outer = index.find_metadata("nested")->array();
    auto ints = outer->next()->array();
    CHECK(ints->next()->as<std::int32_t>() == -9);
    auto flags = outer->next()->array();
    CHECK(flags->next()->as<bool>() == true && flags->next()->as<bool>() == false);
    CHECK(!outer->next());

    constexpr std::array<u64, 7> sizes{96, 10, 12, 136, 864, 132, 100};
    constexpr std::array<u64, 7> offsets{0, 128, 256, 384, 640, 1536, 1792};
    constexpr std::array<unsigned, 7> types{0, 1, 30, 8, 12, 16, 19};
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        const auto& t = index.tensors()[i];
        CHECK(t.name.data() == start + t.info_offset + 8 && index.find_tensor(t.name) == &t);
        CHECK(t.byte_size == sizes[i] && t.offset == offsets[i]);
        CHECK(static_cast<unsigned>(t.type) == types[i]);
        CHECK(t.file_offset == w.data_offset + t.offset && t.file_offset % 128 == 0);
        CHECK(w.bytes[t.file_offset] == std::byte{0x5a});
    }
    const auto* up = index.find_tensor("up");
    const auto* down = index.find_tensor("down");
    CHECK(up->n_dims == 4 && (up->dims == std::array<u64, 4>{3, 2, 2, 2}));
    CHECK(down->n_dims == 1 && down->dims[1] == 1);
    const std::array requested{down, up, down};
    const auto reads = plan_tensors(requested);
    CHECK(reads && reads.value.metrics().raw_bytes == 116);
    CHECK(reads.value.mappings(1).front().offset_within_segment == up->file_offset);
    const auto header = std::span(w.bytes).first(w.directory_size);
    CHECK(parse_directory(header, w.file_size));
    CHECK(parse_directory(header, w.file_size - 1).error.code == out_of_range);
    CHECK(parse_directory(header, 0).error.code == out_of_range);
    expect(header, out_of_range);
    for (std::size_t n = 0; n < w.bytes.size(); ++n)
        expect(std::span(w.bytes).first(n), n < w.directory_size ? truncated : out_of_range);
    CHECK(parse(w.bytes, {.max_array_elements = 8, .max_array_depth = 2}));
    expect(w.bytes, limit_exceeded, {.max_array_elements = 7});
    expect(w.bytes, limit_exceeded, {.max_array_depth = 1});
    expect(w.bytes, limit_exceeded, {.max_tensors = 6});
    expect(w.bytes, limit_exceeded, {.max_metadata = 3});
}

void wire_layouts() {
    struct WireBlock { unsigned id, elements, bytes; };
    constexpr WireBlock blocks[]{
        {0, 1, 4}, {1, 1, 2}, {2, 32, 18}, {3, 32, 20}, {6, 32, 22}, {7, 32, 24},
        {8, 32, 34}, {9, 32, 36}, {10, 256, 84}, {11, 256, 110}, {12, 256, 144},
        {13, 256, 176}, {14, 256, 210}, {15, 256, 292}, {16, 256, 66}, {17, 256, 74},
        {18, 256, 98}, {19, 256, 50}, {20, 32, 18}, {21, 256, 110}, {22, 256, 82},
        {23, 256, 136}, {24, 1, 1}, {25, 1, 2}, {26, 1, 4}, {27, 1, 8}, {28, 1, 8},
        {29, 256, 56}, {30, 1, 2}, {34, 256, 54}, {35, 256, 66}, {39, 32, 17}, {40, 64, 36}
    };
    for (auto block : blocks) {
        Writer w;
        const auto fields = w.tensor("t", GgmlType::I8, {block.elements, 3});
        w.finish(false);
        w.patch(fields.type, static_cast<std::uint32_t>(block.id));
        const auto size = 3 * block.bytes;
        const auto parsed = parse_directory(w.bytes, w.data_offset + size);
        CHECK(parsed && parsed.value.tensors().front().byte_size == size);
    }

    Writer big(4096, std::endian::big);
    big.tensor("t", GgmlType::F16, {7});
    big.finish();
    std::reverse(big.bytes.begin(), big.bytes.begin() + 4);
    const auto reversed = parse(big.bytes);
    CHECK(reversed && reversed.value.tensors().front().file_offset == 4096);
}

void bad_metadata() {
    Writer w;
    const auto align = w.scalar("general.alignment", ValueType::u32, 32u);
    const auto flag = w.scalar("flag", ValueType::boolean, std::uint8_t{1});
    const auto text = w.key("text", ValueType::string);
    w.string("abcd");
    const auto array = w.key("array", ValueType::array);
    w.elements(ValueType::u64, 0);
    w.finish();
    const auto result = parse(w.bytes);
    CHECK(result && !result.value.find_metadata("array")->array()->next());

    auto corrupt = [&](std::size_t at, auto replacement, ErrorCode code, Limits limits = {}) {
        auto copy = w;
        copy.patch(at, replacement);
        expect(copy.bytes, code, limits);
    };
    corrupt(0, 0u, bad_magic);
    corrupt(4, 2u, unsupported_version);
    corrupt(8, largest, limit_exceeded);
    corrupt(16, largest, limit_exceeded);
    corrupt(24, u64{65536}, invalid_value);
    corrupt(align, 0u, invalid_alignment);
    corrupt(align, 48u, invalid_alignment);
    corrupt(align - 4, ValueType::i32, invalid_alignment);
    corrupt(flag, std::uint8_t{2}, invalid_value);
    corrupt(flag - 4, 13u, invalid_type);
    corrupt(text, largest, truncated);
    corrupt(array, 99u, invalid_type);
    corrupt(array + 4, largest, limit_exceeded);
    corrupt(array + 4, largest, overflow, {.max_array_elements = largest});
    corrupt(array + 4, u64{4}, truncated);

    Writer duplicate;
    duplicate.scalar("k", ValueType::u32, 1u);
    duplicate.scalar("k", ValueType::u32, 2u);
    duplicate.finish();
    expect(duplicate.bytes, duplicate_key);

    Writer deep;
    deep.key("deep", ValueType::array);
    for (unsigned i = 0; i < Limits::hard_depth; ++i) deep.elements(ValueType::array, 1);
    deep.elements(ValueType::i8, 0);
    deep.finish();
    expect(deep.bytes, limit_exceeded, {.max_array_depth = 999});

    Writer flags;
    flags.key("flags", ValueType::array);
    flags.elements(ValueType::boolean, 2);
    flags.put<std::uint8_t>(1);
    flags.put<std::uint8_t>(255);
    flags.finish(false);
    expect(flags.bytes, invalid_value);
    CHECK(parse(flags.bytes).error.offset == flags.bytes.size() - 1);
    flags.bytes.pop_back();
    expect(flags.bytes, truncated);
}

void bad_tensors() {
    Writer w;
    const auto a = w.tensor("a", GgmlType::F32, {8, 1});
    const auto b = w.tensor("b", GgmlType::Q8_0, {32, 2});
    w.finish();
    auto corrupt = [&](std::size_t at, auto replacement, ErrorCode code) {
        auto copy = w;
        copy.patch(at, replacement);
        expect(copy.bytes, code);
    };
    corrupt(a.name, u64{0}, invalid_value);
    corrupt(a.name, u64{65}, invalid_value);
    corrupt(b.name + 8, 'a', duplicate_tensor);
    corrupt(a.rank, 0u, invalid_dimensions);
    corrupt(b.rank, 5u, invalid_dimensions);
    corrupt(a.dims, u64{0}, invalid_dimensions);
    corrupt(a.dims, largest, overflow);
    corrupt(b.dims, largest, overflow);
    corrupt(b.dims, u64{16}, invalid_dimensions); // Product divisible, row isn't.
    corrupt(b.type, 4u, invalid_type);
    corrupt(a.offset, u64{1}, misaligned_tensor);
    corrupt(a.offset, largest - 31, overflow);
    corrupt(b.offset, largest - 31 - w.data_offset, overflow);
    corrupt(b.offset, u64{64}, out_of_range);
    corrupt(b.offset, u64{0}, overlapping_tensors);
    w.patch(a.offset, u64{96});
    w.patch(b.offset, u64{0});
    CHECK(parse_directory(w.bytes, w.data_offset + 128));

    Writer huge;
    auto fields = huge.tensor("huge", GgmlType::I8, {1});
    huge.finish(false);
    huge.patch(fields.dims, largest - huge.data_offset);
    CHECK(parse_directory(huge.bytes, largest));
    huge.patch(fields.dims, largest - huge.data_offset + 1);
    const auto error = parse_directory(huge.bytes, largest).error;
    CHECK(error.code == overflow && error.offset == fields.offset);
}

} // namespace

int main() {
    all_types(std::endian::little);
    all_types(std::endian::big);
    wire_layouts();
    bad_metadata();
    bad_tensors();
    Writer empty;
    empty.finish(false);
    CHECK(parse(empty.bytes));
}
