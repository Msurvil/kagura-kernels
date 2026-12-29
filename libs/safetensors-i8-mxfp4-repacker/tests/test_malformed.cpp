#include <mxfp4/safetensors.hpp>

#include "check.hpp"
#include "synthetic.hpp"

using namespace mxfp4;
using namespace synthetic;

static void invalid(const Buffer& bytes) {
    MemoryReader reader(bytes);
    rejects([&] { parse_header(reader); });
}

void test() {
    for (std::size_t n = 0; n <= 8; ++n) invalid(Buffer(n, 0));
    invalid(Buffer(10, 255));
    auto oversized = file("{}");
    oversized[7] = 1;
    invalid(oversized);
    auto valid = matrix(2, 64, false);
    for (std::size_t n = 0; n < valid.size(); ++n)
        invalid(Buffer(valid.begin(), valid.begin() + n));
    // Even if the declared length matches, no prefix of this JSON object is valid.
    const std::string descriptor = R"({"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})";
    for (std::size_t n = 0; n < descriptor.size(); ++n)
        invalid(file(descriptor.substr(0, n), Buffer(1)));

    for (const auto* json : {
        "", "[]", " {}", "{}x", "{}\n", "{,}", "{}{}", "{\"x\":null}",
        R"({"__metadata__":[]})",
        R"({"__metadata__":{},"__metadata__":{}})",
        R"({"__metadata__":{"a":"","\u0061":"x"}})",
        R"({"__metadata__":{"a":1}})",
        R"({"__metadata__":{"a":"\x20"}})",
        R"({"__metadata__":{"a":"\u0z00"}})",
        R"({"__metadata__":{"a":"\ud800"}})",
        R"({"__metadata__":{"a":"\udfff"}})",
        R"({"__metadata__":{"a":"\ud800\ud800"}})",
        R"({"x":{"dtype":"U8","shape":[0]}})",
        R"({"x":{"dtype":"U8","shape":[0],"data_offsets":[0,0],}})",
        R"({"x":{"dtype":"U8","shape":[0],"data_offsets":[0,0],"extra":42}})",
        R"({"x":{"dtype":"U8","shape":[0],"data_offsets":[0,0],"\u0073hape":[0]}})",
        R"({"x":{"dtype":"U8","shape":[0],"data_offsets":[0,0]},"\u0078":{"dtype":"U8","shape":[0],"data_offsets":[0,0]}})",
        R"({"x":{"dtype":"unknown","shape":[0],"data_offsets":[0,0]}})",
        R"({"x":{"dtype":"U8","shape":[0],"data_offsets":[0,0,0]}})",
        R"({"x":{"dtype":"U8","shape":[0],"data_offsets":[0]}})",
        R"({"x":{"dtype":"U8","shape":[0],"data_offsets":[1,0]}})",
        R"({"x":{"dtype":"U8","shape":[0],"data_offsets":[0,18446744073709551616]}})",
        R"({"x":{"dtype":"U8","shape":[0],"data_offsets":[0,0]},})"
    }) invalid(file(json));

    for (auto text : {"\n", "\xc0\xaf", "\xe0\x80\x80", "\xf0\x80\x80\x80",
                      "\x80", "\xc2 ", "\xf4\x90\x80\x80", "\xed\xa0\x80"}) {
        invalid(file(std::string("{\"__metadata__\":{\"a\":\"") + text + "\"}}"));
    }

    for (auto dim : {"00", "-0", "+0", "0.0", "0e1", "0,", "false", "[0]", "\"0\"",
                     "18446744073709551616", "9223372036854775808,2"}) {
        Tensors tensors;
        tensors.add("a", "U8", std::string("[") + dim + "]", {});
        invalid(tensors.finish());
    }
    Tensors overflow;
    overflow.add("a", "F64", "[2305843009213693952]", {});
    invalid(overflow.finish());
    invalid(file("{}", Buffer(1)));
    invalid(file(descriptor, Buffer(2)));
    for (auto offsets : {"[0,1]", "[2,3]", "[1,3]", "[1,0]", "[2,2]"}) {
        const std::string json = R"({"a":{"dtype":"U8","shape":[],"data_offsets":[0,1]},"b":{"dtype":"U8","shape":[],"data_offsets":)";
        invalid(file(json + offsets + "}}", Buffer(2)));
    }
    const auto gap = R"({"x":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})";
    invalid(file(gap, Buffer(2)));
}
