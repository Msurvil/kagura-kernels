#include <mxfp4/safetensors.hpp>

#include "check.hpp"
#include "synthetic.hpp"

using namespace mxfp4;
using namespace synthetic;

void test() {
    const auto json = R"({
        "__metadata__": {"note":"\"\\\/\b\f\n\r\t","empty":""},
        "scalar": {"shape": [],"dtype":"BF16","data_offsets":[3,5]},
        "x\uD83D\uDE80": {"data_offsets":[0,3],"dtype":"\u00558","shape":[1,3]},
        "a\u0000b": {"dtype":"F32","shape":[0,5],"data_offsets":[3,3]}
    }  )";
    const auto bytes = file(json, Buffer{1, 2, 3, 4, 5});
    MemoryReader source(bytes);
    const auto header = parse_header(source);
    CHECK(header.data_start == bytes.size() - 5);
    CHECK(header.tensors.size() == 3);
    const auto& first = header.tensors.at("x\xf0\x9f\x9a\x80");
    CHECK(first.dtype == "U8" && first.begin == 0 && first.end == 3);
    CHECK(first.shape.size() == 2 && first.shape[0] == 1 && first.shape[1] == 3);
    CHECK(header.tensors.at("scalar").shape.empty());
    CHECK(header.tensors.at(std::string("a\0b", 3)).shape.front() == 0);
    HeaderLimits exact{length(bytes), 3, 2};
    CHECK(parse_header(source, exact).data_start == header.data_start);
    auto limits = exact;
    --limits.max_header_bytes;
    rejects([&] { parse_header(source, limits); });
    limits = exact;
    --limits.max_tensors;
    rejects([&] { parse_header(source, limits); });
    limits = exact;
    --limits.max_rank;
    rejects([&] { parse_header(source, limits); });

    const auto empty = file("{}");
    MemoryReader no_data(empty);
    CHECK(parse_header(no_data).tensors.empty());

    Tensors types;
    types.add("a", "F8_E4M3", "[1]", Buffer(1));
    types.add("b", "I16", "[1]", Buffer(2));
    types.add("c", "U32", "[1]", Buffer(4));
    types.add("d", "F64", "[1]", Buffer(8));
    types.add("\xc2\xaf\xe2\x82\xac\xf0\x90\x80\x80", "BOOL", "[]", Buffer(1));
    const auto type_file = types.finish();
    MemoryReader type_reader(type_file);
    CHECK(parse_header(type_reader).tensors.size() == 5);
}
