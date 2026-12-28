// SPDX-License-Identifier: MIT
#include "check.hpp"
#include "fixture.hpp"

#include <algorithm>
#include <iterator>
#include <limits>
#include <string>
#include <string_view>

using namespace safetensors;
using namespace std::string_view_literals;
using fixture::raw_file;
using E = ErrorCode;

namespace {
void round_trip() {
    struct Type { DType dtype; std::string_view name; std::size_t width; };
    constexpr Type cases[] = {
        {DType::BOOL, "BOOL", 1}, {DType::U8, "U8", 1}, {DType::I8, "I8", 1},
        {DType::F8_E4M3, "F8_E4M3", 1}, {DType::F8_E5M2, "F8_E5M2", 1},
        {DType::I16, "I16", 2}, {DType::U16, "U16", 2}, {DType::F16, "F16", 2},
        {DType::BF16, "BF16", 2}, {DType::I32, "I32", 4}, {DType::U32, "U32", 4},
        {DType::F32, "F32", 4}, {DType::I64, "I64", 8}, {DType::U64, "U64", 8},
        {DType::F64, "F64", 8}
    };
    fixture::Builder builder;
    builder.metadata("version", "1").metadata("a\"b", "x\n\0"sv);
    for (auto [type, name, width] : cases) {
        CHECK(dtype_name(type) == name);
        CHECK(element_size(type) == width);
        builder.tensor(name, type, {2, 3});
    }
    builder.tensor("scalar", DType::F32, {}).tensor("zero", DType::U64, {7, 0});
    const auto file = builder.finish();
    auto view = success(parse(file));
    CHECK(view.file_size() == file.size());
    CHECK(view.tensors().size() == std::size(cases) + 2);
    CHECK(view.payload_offset() % 8 == 0);
    CHECK(view.metadata().size() == 2);
    CHECK(view.find_metadata("a\"b")->value == "x\n\0"sv);
    CHECK(view.find_metadata("version")->value == "1");
    CHECK(!view.find_metadata("other"));
    CHECK(!view.find("other"));
    CHECK(!view.find("__metadata__"));
    CHECK(std::is_sorted(view.tensors().begin(), view.tensors().end(),
                         [](const Tensor& a, const Tensor& b) { return a.name < b.name; }));
    const auto* base = reinterpret_cast<const char*>(file.data());
    const std::string_view header(base + 8, static_cast<std::size_t>(view.payload_offset()) - 8);
    CHECK(view.find("BOOL")->name.data() == header.data() + header.find("BOOL"));
    auto offset = static_cast<std::size_t>(view.payload_offset());
    for (auto [type, name, width] : cases) {
        const auto* t = view.find(name);
        CHECK(t && t->dtype == type);
        CHECK(t->shape == std::vector<std::uint64_t>{2, 3});
        CHECK(t->file_range == ByteRange{offset, offset + width * 6});
        CHECK(t->bytes.size() == width * 6);
        CHECK(t->bytes.data() == file.data() + offset);
        CHECK(t->bytes.front() == static_cast<std::byte>((offset - view.payload_offset()) % 251));
        offset += t->bytes.size();
    }
    CHECK(view.find("scalar")->shape.empty());
    CHECK(view.find("scalar")->bytes.size() == 4);
    CHECK(view.find("zero")->bytes.empty());
    CHECK(view.find("zero")->file_range == ByteRange{file.size(), file.size()});
    CHECK(dtype_name(static_cast<DType>(99)).empty());
    CHECK(element_size(static_cast<DType>(99)) == 0);
}

void strings_and_order() {
    auto file = raw_file(R"({
        "\u005f_metadata__":{"\u20ac":"\"\/\\\b\f\n\r\t\u0000\u00e9\u20AC\uD83D\uDE00"},
        "w\u0065ight":{"data_offsets" : [ 1, 3 ], "shape": [ 2 ], "dtyp\u0065":"U\u0038"},
        "雪":{"shape":[],"dtype":"BOOL","data_offsets":[0,1]},
        "":{"shape":[0],"dtype":"BOOL","data_offsets":[2,2]}
    }  )", 3);
    file.insert(file.begin(), std::byte{0}); // Exercise an unaligned prefix.
    auto original = success(parse(std::span(file).subspan(1)));
    auto view = std::move(original);
    CHECK(view.find("weight")->bytes[0] == std::byte{1});
    CHECK(view.find("雪")->bytes.size() == 1);
    CHECK(view.find("")->bytes.empty());
    CHECK(view.find_metadata("€")->value == "\"/\\\b\f\n\r\t\0é€😀"sv);

    const auto boundary = raw_file(
        R"({"__metadata__":{"\u007f\u0080\u07ff\u0800\ud7ff\ue000\uffff\udbff\udfff":"ok"}})");
    const auto parsed = success(parse(boundary));
    CHECK(parsed.find_metadata("\x7f\xc2\x80\xdf\xbf\xe0\xa0\x80\xed\x9f\xbf\xee\x80\x80"
                               "\xef\xbf\xbf\xf4\x8f\xbf\xbf")->value == "ok");
    const auto empty = raw_file("{} \r\n\t");
    CHECK(success(parse(empty)).tensors().empty());
}

void reject(std::string_view json, E code, std::size_t payload = 0) {
    const auto bytes = raw_file(json, payload);
    CHECK(failure(parse(bytes), code).position <= bytes.size());
}

void malformed() {
    const auto small = raw_file("{}");
    for (std::size_t i = 0; i < small.size(); ++i)
        failure(parse(std::span(small).first(i)), i < 8 ? E::truncated_prefix : E::truncated_header);
    auto huge = small;
    fixture::prefix(huge, std::numeric_limits<std::uint64_t>::max());
    failure(parse(huge), E::header_too_large);
    failure(parse(huge, {.max_header_bytes = std::numeric_limits<std::uint64_t>::max()}),
            E::truncated_header);
    failure(parse(small, {.max_header_bytes = 1}), E::header_too_large);
    CHECK(success(parse(small, {.max_header_bytes = 2})).tensors().empty());

    for (const auto* bad : {
        "", "[]", " {}", "{", "{}{}", "{}x", "{,}", R"({"x" {}})", R"({"x":false})",
        R"({"__metadata__":null})", R"({"__metadata__":{"k":1}})", R"({"__metadata__":{},})",
        R"({"__metadata__":{"k":"v",}})", R"({"__metadata__":{"k":"v" "x":"y"}})",
        R"({"x":{"data_offsets":[1]}})",
        R"({"x":{"data_offsets":[1,2,3]}})", R"({"x":{"shape":[1.0]}})",
        R"({"x":{"shape":[1e3]}})", R"({"x":{"shape":null}})", R"({"x":{"dtype":1}})",
        R"({"\uD800":{}})", R"({"\uDC00":{}})", R"({"\uDFFF":{}})", R"({"\uD800\u0000":{}})",
        R"({"\u0x00":{}})", R"({"\q":{}})", R"({"\u1)", R"({"unclosed)", R"({"x\)"
    }) {
        reject(bad, E::invalid_json);
    }
    reject(R"({"x":{"shape":[1,]}})", E::invalid_number);
    reject("{\"a\0b\":{}}"sv, E::invalid_json);
    reject("{}\0"sv, E::invalid_json);
    for (auto bytes : {"\x80", "\xc0\x80", "\xc1\xbf", "\xc2\x01", "\xe0\x80\x80",
                       "\xe2\x82", "\xed\xa0\x80", "\xf0\x8f\xbf\xbf", "\xf4\x90\x80\x80",
                       "\xf5\x80\x80\x80", "\xff"}) {
        reject(std::string("{\"__metadata__\":{\"k\":\"") + bytes + "\"}}", E::invalid_utf8);
    }
    reject("{\"\xe0", E::invalid_utf8);
    reject(R"({"t":{}})", E::invalid_schema);
    reject(R"({"t":{"dtype":"U8","shape":[]}})", E::invalid_schema);
    reject(R"({"t":{"extra":0}})", E::invalid_schema);
    reject(R"({"t":{"dtype":"f32"}})", E::invalid_dtype);
    reject(R"({"__metadata__":{},"__metadata__":{}})", E::duplicate_key);
    reject(R"({"__metadata__":{"a":"one","\u0061":"two"}})", E::duplicate_key);
    reject(R"({"t":{"dtype":"U8","dtyp\u0065":"U8"}})", E::duplicate_key);
    reject(R"({"t":{"shape":[],"shape":[]}})", E::duplicate_key);
    reject(R"({"t":{"data_offsets":[0,0],"data_offsets":[0,0]}})", E::duplicate_key);
    reject(R"({"a":{"dtype":"U8","shape":[0],"data_offsets":[0,0]},
              "\u0061":{"dtype":"U8","shape":[0],"data_offsets":[0,0]}})", E::duplicate_key);
    reject(R"({"x":{"shape":)" + std::string(50000, '['), E::invalid_number);
}

void numbers_and_ranges() {
    for (const auto* value : {"-1", "-0", "+0", "01", "00", "18446744073709551616",
                              "null", "[]", "true"}) {
        reject(std::string(R"({"t":{"shape":[)") + value + "]}}", E::invalid_number);
    }
    reject(R"({"t":{"data_offsets":[-1,0]}})", E::invalid_number);
    reject(R"({"t":{"data_offsets":[0,-1]}})", E::invalid_number);
    reject(R"({"t":{"data_offsets":[0,18446744073709551616]}})", E::invalid_number);
    reject(R"({"t":{"dtype":"U8","shape":[],"data_offsets":[2,1]}})", E::invalid_range, 2);
    reject(R"({"t":{"dtype":"F16","shape":[2,3],"data_offsets":[0,6]}})", E::size_mismatch, 6);
    reject(R"({"t":{"dtype":"U8","shape":[],"data_offsets":[0,0]}})", E::size_mismatch);
    reject(R"({"t":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}})", E::out_of_bounds, 1);
    reject(R"({"t":{"dtype":"U8","shape":[0],"data_offsets":[1,1]}})", E::out_of_bounds);
    reject(R"({"t":{"dtype":"U8","shape":[],"data_offsets":[18446744073709551614,18446744073709551615]}})",
           E::out_of_bounds);
    reject(R"({"t":{"dtype":"U8","shape":[2,4294967296,4294967296],"data_offsets":[0,0]}})",
           E::size_overflow);
    reject(R"({"t":{"dtype":"F64","shape":[2305843009213693952],"data_offsets":[0,0]}})",
           E::size_overflow);
    const auto zero = raw_file(
        R"({"t":{"dtype":"F64","shape":[18446744073709551615,2,0],"data_offsets":[0,0]}})");
    CHECK(success(parse(zero)).find("t")->bytes.empty());
    failure(parse(zero, {.max_rank = 2}), E::limit_exceeded);
    const auto overlap = raw_file(R"({
        "z":{"dtype":"U8","shape":[8],"data_offsets":[1,9]},
        "b":{"dtype":"I16","shape":[1],"data_offsets":[3,5]},
        "a":{"dtype":"U8","shape":[0],"data_offsets":[4,4]}
    })", 9);
    failure(parse(overlap), E::overlap);
    CHECK(success(parse(overlap, {.check_overlap = false})).tensors().size() == 3);
    failure(parse(overlap, {.max_entries = 2}), E::limit_exceeded);
    const auto alias = raw_file(R"({
        "x":{"dtype":"U16","shape":[],"data_offsets":[0,2]},
        "y":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}
    })", 2);
    failure(parse(alias), E::overlap);
    const auto shared = success(parse(alias, {.check_overlap = false}));
    CHECK(shared.find("x")->bytes.data() == shared.find("y")->bytes.data());
    failure(parse(std::span(alias).first(alias.size() - 1), {.check_overlap = false}), E::out_of_bounds);
    const auto mixed = fixture::Builder().metadata("k", "v").tensor("a", DType::U8, {1}).finish();
    failure(parse(mixed, {.max_entries = 1}), E::limit_exceeded);
    CHECK(success(parse(mixed, {.max_entries = 2})).metadata().size() == 1);
}
} // namespace

int main() {
    round_trip();
    strings_and_order();
    malformed();
    numbers_and_ranges();
}
