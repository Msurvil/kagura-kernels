#include "support.hpp"
#include <algorithm>

namespace test {
struct Reader {
    std::string_view rest;

    std::string_view take(std::size_t n) {
        test::check(rest.size() >= n);
        auto value = rest.substr(0, n);
        rest.remove_prefix(n);
        return value;
    }
    std::uint64_t number(unsigned n = 8) {
        auto bytes = take(n);
        std::uint64_t value = 0;
        for (unsigned i = 0; i < n; ++i)
            value |= std::uint64_t{static_cast<unsigned char>(bytes[i])} << (i * 8);
        return value;
    }
    std::string_view string() { return take(static_cast<std::size_t>(number())); }
};

void layout(stgguf::Target target, const Dir& dir) {
    using namespace stgguf;
    const bool preserve = target == Target::preserve;
    const bool half = target == Target::f16;
    const bool mx = target == Target::mxfp8;
    std::string header = "{\"__metadata__\":{\"tag\":\"ok\"}";
    std::string data;
    const std::string keys[] = {"matrix", "vec", "scalar", "tag", "flags"};
    const std::string types[] = {"F32", "BF16", "F16", "I8", "U8"};
    const std::string shape[] = {"2,32", "32", "", "2", "3"};
    std::string values[] = {"", "", test::le(0x3c00, 2), test::le(0xff80, 2), "abc"};
    for (int i = 0; i < 64; ++i) {
        values[0] += test::f32(static_cast<float>(i));
        if (i < 32) values[1] += test::bf16(-1.0f);
    }
    for (int i = 0; i < 5; ++i) {
        header += "," + test::field(keys[i], types[i], shape[i], data.size(), data.size() + values[i].size());
        data += values[i];
    }
    test::shard(dir / "x", header + "}", data);
    const auto stats = stgguf::convert(Paths{dir / "x"}, dir / "y", {target});
    test::check(stats.complete && stats.source_bytes == data.size() && stats.written_tensors == 5);
    auto file = test::read_file(dir / "y");
    Reader r{file};
    test::check(r.take(4) == "GGUF" && r.number(4) == 3 && r.number() == 5 && r.number() == 5);
    test::check(r.string() == "general.architecture" && r.number(4) == 8 && r.string() == "safetensors");
    test::check(r.string() == "general.alignment" && r.number(4) == 4 && r.number(4) == 32);
    const std::string encoding = half ? "F16" : mx ? "MXFP8" : "Q8_0";
    for (int m = 0; m < 2; ++m) {
        test::check(r.string() == (m ? "st.encoding" : "st.source_dtype"));
        test::check(r.number(4) == 9 && r.number(4) == 8 && r.number() == 5);
        for (int i = 0; i < 5; ++i)
            test::check(r.string() == (m && i < 2 && !preserve ? encoding : types[i]));
    }
    test::check(r.string() == "st.source_rank" && r.number(4) == 9 && r.number(4) == 0 && r.number() == 5);
    for (unsigned rank : {2u, 1u, 0u, 1u, 1u}) test::check(r.number(1) == rank);

    unsigned codes[] = {0, 30, 1, 24, 24};
    unsigned inner[] = {32, 32, 1, 2, 3};
    std::size_t sizes[] = {256, 64, 2, 2, 3};
    if (!preserve) {
        codes[0] = codes[1] = half ? 1 : mx ? 24 : 8;
        if (mx) inner[0] = inner[1] = 33;
        sizes[1] = half ? 64 : mx ? 33 : 34;
        sizes[0] = sizes[1] * 2;
    }
    std::size_t offset = 0;
    for (int i = 0; i < 5; ++i) {
        test::check(r.string() == keys[i] && r.number(4) == (i ? 1u : 2u));
        test::check(r.number() == inner[i]);
        if (!i) test::check(r.number() == 2);
        test::check(r.number(4) == codes[i] && r.number() == offset);
        offset += (sizes[i] + 31) / 32 * 32;
    }
    test::check(file.size() % 32 == 0 && r.rest.size() - offset < 32);
    while (r.rest.size() > offset) test::check(r.number(1) == 0);

    const auto ledger = test::read_file(dir / "y.ndjson");
    std::string_view rows(ledger);
    std::uint64_t source_offset = fs::file_size(dir / "x") - data.size();
    for (int i = 0; i < 5; ++i) {
        const auto position = file.size() - r.rest.size();
        auto payload = r.take(sizes[i]);
        if (preserve || i >= 2) test::check(payload == values[i]);
        auto row = rows.substr(0, rows.find('\n'));
        test::check(row.find("\"output_offset\":" + std::to_string(position) + ",") != row.npos);
        test::check(row.find("\"source_offset\":" + std::to_string(source_offset) + ",") != row.npos);
        test::check(row.find("\"source_sha256\":\"" + test::hash(values[i]) + "\"") != row.npos);
        test::check(row.find("\"output_sha256\":\"" + test::hash(payload) + "\"") != row.npos);
        test::check(row.size() < rows.size());
        rows.remove_prefix(row.size() + 1);
        source_offset += values[i].size();
        while (r.rest.size() % 32) test::check(r.number(1) == 0);
    }
    test::check(r.rest.empty() && rows.empty());
}
} // namespace test

int main() {
    using stgguf::Target;
    test::Dir dir("gguf");
    for (auto t : {Target::preserve, Target::f16, Target::q8_0, Target::mxfp8}) test::layout(t, dir);
}
