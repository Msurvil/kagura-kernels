#include "support.hpp"

int main() {
    fx::Temp dir;
    constexpr auto header = R"({
      "__metadata__": {"key":"v\t\""},
      "z\u03b1\ud83d\udc1d":{"dtype":"F32","shape":[],"data_offsets":[2,6]},
      "empty":{"dtype":"BF16","shape":[2,0,5],"data_offsets":[2,2]},
      "a\\b":{"data_offsets":[0,2],"dtype":"I16","shape":[1]}}  )";
    ggdiff::Archive file(fx::write(dir.file("t.gguf"), fx::json(header, fx::Bytes(6))));
    CHECK(file.format() == ggdiff::Format::Safetensors);
    CHECK(file.tensors().size() == 3);
    CHECK(file.tensors()[0].name == "a\\b");
    CHECK(file.tensors()[1].elements == 0);
    CHECK(file.tensors()[2].name == "z\xce\xb1\xf0\x9f\x90\x9d");
    CHECK(file.tensors()[2].elements == 1);
    const auto report = ggdiff::compare(file, file);
    CHECK(report.tensors[1].metrics->samples == 0);
    CHECK(report.tensors[2].metrics->samples == 1);

    const char* bad[] = {
        R"([])", R"({}x)", R"({"bad\x":{}})", R"({"\ud800":{}})",
        R"({"\udfff":{}})", R"({"__metadata__":{"a":true}})",
        R"({"x":{"dtype":"U8","dtype":"U8","shape":[0],"data_offsets":[0,0]}})",
        R"({"x":{"dtype":"U8","shape":[00],"data_offsets":[0,0]}})",
        R"({"x":{"dtype":"U8","shape":[-1],"data_offsets":[0,0]}})",
        R"({"x":{"shape":[],"data_offsets":[0,0]}})",
        R"({"x":{"dtype":"F32","shape":[1],"data_offsets":[2,1]}})",
        R"({"x":{"dtype":"OTHER","shape":[1],"data_offsets":[0,0]}})"
    };
    for (auto s : bad) CHECK(fx::invalid(fx::json(s)));
    CHECK(fx::invalid(fx::safe({{"t", "U8", {1}, {1}}, {"\\u0074", "U8", {1}, {1}}})));
    CHECK(fx::invalid(fx::safe({{"\xc0\x80", "U8", {1}, {1}}})));
}
