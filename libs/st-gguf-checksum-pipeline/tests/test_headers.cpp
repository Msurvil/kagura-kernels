#include "support.hpp"

int main() {
    test::Dir dir("headers");
    const auto out = dir / "o";
    test::Paths inputs{dir / "i"};
    auto run = [&] { (void)stgguf::convert(inputs, out); };
    const std::string ok = test::field("x", "I8", "1", 0, 1);
    const std::string valid = "{" + ok + "}";
    auto fail = [&](const std::string& header, const std::string& data = "x") {
        test::shard(inputs[0], header, data);
        test::rejects(run);
        test::check(!test::fs::exists(dir / "o.part") && !test::fs::exists(out));
    };
    fail("{}", "");
    fail(" " + valid);
    fail(valid + "xx");
    fail("{" + ok + ",}");
    fail("{" + ok + "," + test::field("\\u0078", "U8", "1", 1, 2) + "}", "xy");
    for (const auto* key : {"", "\\u0000", "\\uD800", "\\udfff", "\\uD800\\u0041", "\\x01",
                             "\xc0\x81", "\xe0\x80\x80", "\xf4\x91\x80\x80", "\xed\xa0\x80", "\n"})
        fail("{" + test::field(key, "I8", "1", 0, 1) + "}");
    for (const auto* shape : {"0", "-1", "01", "1e0", "1.0", "1,", "1,1,1,1,1",
                              "999999999999999999999999", "4294967296,4294967296"})
        fail("{" + test::field("x", "I8", shape, 0, 1) + "}");
    for (const auto* meta : {"null", "{\"x\":3}", "{\"x\":\"\",\"x\":\"\"}", "{},\"__metadata__\":{}"})
        fail("{\"__metadata__\":" + std::string(meta) + "," + ok + "}");
    for (const auto* desc : {"{}", "{\"dtype\":\"I8\",\"shape\":[1]}",
                             "{\"dtype\":\"I8\",\"shape\":[1],\"data_offsets\":[0,1],\"shape\":[1]}",
                             "{\"dtype\":\"I8\",\"shape\":[1],\"data_offsets\":[0,1],\"extra\":2}"})
        fail("{\"x\":" + std::string(desc) + "}");
    fail("{" + test::field("x", "F64", "1", 0, 1) + "}");
    fail("{" + test::field("x", "F32", "1", 0, 1) + "}");
    fail("{" + test::field("x", "I8", "1", 1, 0) + "}");
    fail("{" + test::field("x", "I8", "1", 1, 2) + "}", "ab");
    fail("{" + ok + "," + test::field("y", "I8", "1", 0, 1) + "}");
    fail(valid, "");
    fail(valid, "ab");
    for (std::size_t i = 0; i < valid.size(); ++i) fail(valid.substr(0, i));

    auto escaped = test::field("A\\uD83D\\uDE03\\\"\\n", "U8", "1", 0, 1);
    test::shard(inputs[0], "{ " + escaped + " }", "z");
    run();
    const auto row = test::read_file(dir / "o.ndjson");
    test::check(row.find("A\xf0\x9f\x98\x83\\\"\\u000a") != row.npos);
    inputs.push_back(dir / "j");
    test::shard(inputs.back(), "{" + escaped + "}", "y");
    test::rejects(run);
    test::check(test::read_file(dir / "o.ndjson") == row);
}
