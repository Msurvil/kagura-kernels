#include "support.hpp"
#include "safetensors.hpp"

#include <array>
#include <iostream>
#include <sstream>

namespace {
using namespace fixture;
using namespace base_extractor;
using namespace base_extractor::detail;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string("check failed at line ") + std::to_string(__LINE__) + ": " #expr); } while (false)

template<class F>
void rejects(F operation, std::string_view message) {
    try {
        operation();
    } catch (const std::exception& e) {
        if (std::string_view(e.what()).find(message) != std::string_view::npos) return;
        throw;
    }
    throw std::runtime_error("expected rejection: " + std::string(message));
}

std::string bytes(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    CHECK(input.good());
    return {std::istreambuf_iterator<char>(input), {}};
}

Json parse(const std::string& text) {
    std::istringstream input(text);
    return Json::parse(input, text.size());
}

std::string filename(int i) { return "model-0" + std::to_string(i) + "-of-08.safetensors"; }

void generate(const fs::path& dir) {
    fs::create_directories(dir);
    Json index;
    Size total = 0;
    for (int i = 0; i < 8; ++i) {
        const auto layer = "layer." + std::to_string(i) + ".";
        Json header;
        header["__metadata__"]["format"] = "pt";
        header["__metadata__"]["info"] = "a \"quote\", backslash \\, newline\n and \xc3\xa9";
        std::string data;
        auto tensor = [&](const std::string& name, const std::string& type, Size width) {
            const Size begin = data.size();
            for (Size j = 0; j < 15 * width; ++j) {
                data += static_cast<char>((static_cast<Size>(i) * 43 + begin + 71 * j) & 255);
            }
            auto& entry = header[name];
            entry["shape"] = Json::Array{Size{3}, Size{5}};
            entry["dtype"] = type;
            entry["data_offsets"] = Json::Array{begin, Size{data.size()}};
            index["weight_map"][name] = filename(i);
        };
        if (i != 1) {
            tensor(layer + "shared.weight", "BF16", 2);
            tensor(layer + "embedding", "F8_E4M3", 1);
        }
        if (i != 0) {
            tensor(layer + "experts.3.w", "I8", 1);
            tensor(layer + "experts.3.scale", "F8_E8M0", 1);
        }
        if (i != 1) {
            tensor(layer + "dense.scale", "F8_E8M0", 1);
            tensor(layer + "dense.weight", "I8", 1);
        }
        total += data.size();
        // Extra whitespace distinguishes byte-copying from reserialization.
        write(dir / filename(i), prefix(header.dump() + "         ") + data);
    }
    index["metadata"]["total_size"] = total;
    index["metadata"]["other"] = parse(R"([true, null, -3.70e2])");
    write(dir / index_name, index.dump());
}

struct Contents {
    Json header;
    std::string payload;
    explicit Contents(const fs::path& file) {
        const auto all = bytes(file);
        Size n = 0;
        for (unsigned j = 8; j > 0; --j) n = n * 256 + static_cast<unsigned char>(all.at(j - 1));
        CHECK(n % 8 == 0 && n <= all.size() - 8);
        header = parse(all.substr(8, static_cast<std::size_t>(n)));
        payload = all.substr(static_cast<std::size_t>(n + 8));
    }
    std::string tensor(const std::string& key) const {
        const auto& offsets = header.at(key).at("data_offsets").array();
        const Size start = offsets.at(0).u64(), end = offsets.at(1).u64();
        CHECK(start <= end && end <= payload.size());
        return payload.substr(static_cast<std::size_t>(start), static_cast<std::size_t>(end - start));
    }
};

Options dense(bool resume = false) {
    Options opts;
    opts.resume = resume;
    opts.exclude.globs = {"*.experts.*"};
    return opts;
}

void parity(const fs::path& src, const fs::path& dst) {
    const auto stats = extract(src, dst, dense());
    CHECK(stats.copied == 1 && stats.repacked == 6 && stats.dropped == 1);
    CHECK(stats.tensors == 28 && stats.payload_bytes == 525);
    CHECK(verify(dst).verified == 7);
    const auto index = read_json(dst / index_name);
    const auto manifest = read_json(dst / manifest_name);
    CHECK(index.at("metadata").at("total_size").u64() == 525);
    CHECK(index.at("metadata").at("other").dump() == "[true,null,-3.70e2]");
    CHECK(index.at("weight_map").object().size() == 28);
    CHECK(manifest.at("index_sha256").str() == sha256(bytes(dst / index_name)));
    CHECK(manifest.at("shards").object().size() == 7);
    for (int i = 0; i < 8; ++i) {
        const auto file = filename(i);
        if (i == 1) {
            CHECK(!fs::exists(dst / file));
            continue;
        }
        const Contents in(src / file), out(dst / file);
        const auto& record = manifest.at("shards").at(file);
        CHECK(record.at("sha256").str() == sha256(bytes(dst / file)));
        CHECK(record.at("size").u64() == fs::file_size(dst / file));
        CHECK(out.header.at("__metadata__").dump() == in.header.at("__metadata__").dump());
        CHECK(out.header.object().size() == 5);
        for (const auto& [key, entry] : in.header.object()) {
            if (key == "__metadata__") continue;
            if (key.find(".experts.") != key.npos) {
                CHECK(!out.header.object().contains(key));
                continue;
            }
            CHECK(index.at("weight_map").at(key).str() == file);
            CHECK(entry.at("dtype").str() == out.header.at(key).at("dtype").str());
            CHECK(entry.at("shape").dump() == out.header.at(key).at("shape").dump());
            CHECK(in.tensor(key) == out.tensor(key));
            CHECK(record.at("tensors").at(key).str() == sha256(in.tensor(key)));
        }
    }
}

void scalar_and_empty(const fs::path& src, const fs::path& dst) {
    Json index, header;
    Size position = 0;
    for (auto [dtype, width] : {std::pair{"F16", Size{2}}, {"F32", 4}, {"I64", 8}, {"I32", 4}, {"U8", 1}}) {
        auto& tensor = header[dtype];
        tensor["dtype"] = dtype;
        tensor["shape"] = Json::Array{};
        tensor["data_offsets"] = Json::Array{position, position + width};
        index["weight_map"][dtype] = "x.safetensors";
        position += width;
    }
    header["zero"] = parse(R"({"dtype":"I8","shape":[2,0],"data_offsets":[0,0]})");
    index["weight_map"]["zero"] = "x.safetensors";
    write(src / "x.safetensors", prefix(header.dump()) + std::string(static_cast<std::size_t>(position), 'a'));
    write(src / index_name, index.dump());
    Options opt;
    opt.exclude.prefixes = {"U8"};
    CHECK(extract(src, dst, opt).payload_bytes == 18);
    CHECK(verify(dst).tensors == 5);
    const auto manifest = read_json(dst / manifest_name);
    CHECK(manifest.at("shards").at("x.safetensors").at("tensors").at("zero").str() == sha256(""));
}

void malformed(const std::string& test, const fs::path& src, const fs::path& dst) {
    const auto file = src / "x.safetensors";
    write(src / index_name, R"({"weight_map":{"x":"x.safetensors"}})");
    auto bad = [&](const std::string& data, const std::string& expected) {
        fs::remove_all(dst);
        write(file, data);
        Options drop;
        drop.exclude.globs = {"*"};
        rejects([&] { (void)extract(src, dst, drop); }, expected);
        CHECK(!fs::exists(dst / "x.safetensors") && !fs::exists(dst / index_name));
    };
    if (test == "reject_bad_header") {
        bad("abc", "size");
        bad(std::string(8, '\xff'), "header");
        bad(prefix("{"), "invalid JSON");
        bad(prefix(R"({"x":0,"x":1})"), "duplicate");
        bad(prefix(R"({"x":{"dtype":"I8","shape":[1],"data_offsets":[0,1]},"__metadata__":{"x":3}})") + "a", "string");
        bad(prefix(R"({"x":{"dtype":"F17","shape":[1],"data_offsets":[0,1]}})") + "a", "dtype");
    } else if (test == "reject_bad_offsets") {
        bad(prefix(R"({"x":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}})") + "a", "offsets");
        bad(prefix(R"({"x":{"dtype":"U8","shape":[1],"data_offsets":[1,0]}})") + "a", "offsets");
        bad(prefix(R"({"x":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})") + "ab", "noncontiguous");
        bad(prefix(R"({"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})") + "ab", "unreferenced");
        bad(prefix(R"({"x":{"dtype":"I64","shape":[1],"data_offsets":[0,1]}})") + "a", "offsets");
        write(src / index_name, R"({"weight_map":{"x":"x.safetensors","y":"x.safetensors"}})");
        bad(prefix(R"({"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"y":{"dtype":"I8","shape":[1],"data_offsets":[0,1]}})") + "a", "noncontiguous");
    } else if (test == "reject_overflow") {
        bad(prefix(R"({"x":{"dtype":"F32","shape":[9223372036854775808],"data_offsets":[0,0]}})"), "overflows");
        bad(prefix(R"({"x":{"dtype":"I8","shape":[4294967296,4294967296],"data_offsets":[0,0]}})"), "overflows");
        bad(prefix(R"({"x":{"dtype":"I8","shape":[18446744073709551616],"data_offsets":[0,0]}})"), "unsigned");
        bad(prefix(R"({"x":{"dtype":"I8","shape":[-1],"data_offsets":[0,0]}})"), "unsigned");
        bad(prefix(R"({"x":{"dtype":"I8","shape":[0],"data_offsets":[0,18446744073709551615]}})"), "offsets");
    } else if (test == "reject_bad_index") {
        bad(prefix("{}"), "missing indexed");
        bad(prefix(R"({"other":{}})"), "unindexed");
        write(src / index_name, R"({"weight_map":{"x":"../x.safetensors"}})");
        rejects([&] { (void)extract(src, dst); }, "filename");
        write(src / index_name, R"({"weight_map":{"x":"x.safetensors","y":"X.safetensors"}})");
        rejects([&] { (void)extract(src, dst); }, "collision");
    } else throw std::runtime_error("unknown rejection test");
}

void run(const std::string& test) {
    Temp temp;
    const auto src = temp.root / "src", dst = temp.root / "dst";
    fs::create_directory(src);
    if (test == "offsets_64_bit") {
        // Model a >4 GiB skipped range without requiring a large volume on Windows.
        const std::string name = "big.safetensors";
        write(src / index_name, R"({"weight_map":{"expert":"big.safetensors","tail":"big.safetensors"}})");
        const auto header = prefix(
            R"({"expert":{"dtype":"BF16","shape":[2147483649],"data_offsets":[0,4294967298]},)"
            R"("tail":{"dtype":"I32","shape":[],"data_offsets":[4294967298,4294967302]}})");
        std::istringstream input(header);
        Options opts;
        opts.exclude.prefixes = {"expert"};
        auto shard = read_shard(input, header.size() + 4294967302ULL, name, read_index(src, opts));
        CHECK(shard.tensors.size() == 1 && shard.tensors.front().start == 4294967298ULL);
        CHECK(shard.payload == 4 && !shard.prefix.empty());
        return;
    }
    if (test == "bounded_buffer") {
        constexpr Size n = 19 * 1024 * 1024 + 37;
        large_model(src, n);
        Options opts;
        opts.include.globs = {"table", "dense"};
        const auto stats = extract(src, dst, opts);
        CHECK(stats.payload_bytes == 2 * n && stats.repacked == 1 && stats.copied == 1);
        CHECK(stats.peak_buffer_bytes > 0 && stats.peak_buffer_bytes <= 16 * 1024 * 1024);
        CHECK(verify(dst).peak_buffer_bytes == stats.peak_buffer_bytes);
        const auto manifest = read_json(dst / manifest_name);
        const auto& records = manifest.at("shards");
        CHECK(records.at("a.safetensors").at("tensors").at("table").str() ==
              records.at("b.safetensors").at("tensors").at("dense").str());
        return;
    }
    if (test == "scalar_and_empty") return scalar_and_empty(src, dst);
    if (test.starts_with("reject_bad") || test == "reject_overflow") return malformed(test, src, dst);
    if (test == "json_unicode") {
        const auto json = parse(R"({"\uD834\uDD1E":"\n\u20ac\\\""})");
        CHECK(json.at("\xf0\x9d\x84\x9e").str() == "\n\xe2\x82\xac\\\"");
        CHECK(parse(json.dump()).dump() == json.dump());
        for (const std::string invalid : {"\"\\uD800\"", "\"\xc0\x80\"", "true false", "01", "1.", "1e-"}) {
            rejects([&] { (void)parse(invalid); }, "invalid JSON");
        }
        return;
    }
    generate(src);
    if (test == "eight_shard_parity") return parity(src, dst);
    if (test == "pure_keep") {
        const auto stats = extract(src, dst);
        CHECK(stats.copied == 8 && stats.repacked == 0 && stats.dropped == 0);
        for (int i = 0; i < 8; ++i) CHECK(bytes(src / filename(i)) == bytes(dst / filename(i)));
        rejects([&] { (void)extract(src, dst); }, "empty destination");
        rejects([&] { (void)extract(src, src); }, "must differ");
        return;
    }
    if (test == "pure_drop") {
        Options opts;
        opts.exclude.prefixes = {"layer."};
        const auto stats = extract(src, dst, opts);
        CHECK(stats.dropped == 8 && stats.written_bytes == 0 && stats.tensors == 0);
        CHECK(verify(dst).verified == 0);
        CHECK(read_json(dst / index_name).at("weight_map").object().empty());
        return;
    }
    if (test == "filters") {
        Options opts;
        opts.include.prefixes = {"layer.2.dense"};
        opts.include.globs = {"layer.?.embedding"};
        opts.include.regexes = {"layer[.][34][.]shared[.]weight"};
        opts.exclude.prefixes = {"layer.0."};
        opts.exclude.regexes = {".*[.]scale"};
        CHECK(extract(src, dst, opts).tensors == 9);
        const auto index = read_json(dst / index_name);
        const auto& weights = index.at("weight_map").object();
        CHECK(weights.contains("layer.2.dense.weight") && weights.contains("layer.4.shared.weight"));
        CHECK(!weights.contains("layer.0.embedding") && !weights.contains("layer.2.dense.scale"));
        return;
    }
    (void)extract(src, dst, dense());
    const auto shard = dst / filename(2);
    const auto original = bytes(shard);
    const auto manifest = dst / manifest_name;
    if (test == "mixed_offsets") {
        const Contents out(shard);
        CHECK(out.payload.size() == 75);
        CHECK(out.header.at("layer.2.dense.scale").at("data_offsets").dump() == "[45,60]");
        CHECK(out.header.at("layer.2.dense.weight").at("data_offsets").dump() == "[60,75]");
        CHECK(original.size() % 8 == 75 % 8);
    } else if (test == "resume_truncated") {
        const auto stamp = fs::last_write_time(dst / filename(4));
        fs::resize_file(shard, 11);
        fs::remove(dst / filename(0));
        rejects([&] { (void)verify(dst); }, "missing output");
        const auto stats = extract(src, dst, dense(true));
        CHECK(stats.verified == 5 && stats.repacked == 1 && stats.copied == 1);
        CHECK(bytes(shard) == original && stamp == fs::last_write_time(dst / filename(4)));
        CHECK(extract(src, dst, dense(true)).written_bytes == 0 && verify(dst).verified == 7);
    } else if (test == "resume_checkpoint") {
        auto state = read_json(manifest);
        state["complete"] = false;
        state.object().erase("index_sha256");
        state["shards"].object().erase(filename(7));
        state["shards"].object().erase(filename(6));
        write(manifest, state.dump());
        fs::remove(dst / index_name);
        fs::remove(dst / filename(7));
        write(dst / (filename(7) + ".tmp"), "interrupted");
        write(dst / filename(6), "uncommitted");
        const auto stats = extract(src, dst, dense(true));
        CHECK(stats.verified == 5 && stats.repacked == 2);
        CHECK(!fs::exists(dst / (filename(7) + ".tmp")) && verify(dst).verified == 7);
    } else if (test == "resume_source_change") {
        Options opts;
        opts.resume = true;
        rejects([&] { (void)extract(src, dst, opts); }, "selection changed");
        fs::resize_file(src / filename(2), 20);
        rejects([&] { (void)extract(src, dst, dense(true)); }, "source or tensor");
        CHECK(bytes(shard) == original);
    } else if (test == "reject_corrupt_shard") {
        auto corrupt = original;
        corrupt.back() ^= 1;
        write(shard, corrupt);
        rejects([&] { (void)verify(dst); }, "tensor SHA-256");
        rejects([&] { (void)extract(src, dst, dense(true)); }, "tensor SHA-256");
        CHECK(bytes(shard) == corrupt);
        corrupt = original;
        corrupt.at(corrupt.find("quote")) = 'Q';
        write(shard, corrupt);
        rejects([&] { (void)verify(dst); }, "shard SHA-256");
        rejects([&] { (void)extract(src, dst, dense(true)); }, "shard SHA-256");
    } else if (test == "reject_manifest_tampering") {
        auto state = read_json(manifest);
        const auto good = state.dump();
        state["shards"][filename(2)]["tensors"]["layer.2.dense.scale"] = sha256("");
        write(manifest, state.dump());
        rejects([&] { (void)verify(dst); }, "tensor SHA-256");
        fs::resize_file(shard, 8);
        rejects([&] { (void)extract(src, dst, dense(true)); }, "tensor SHA-256");
        CHECK(fs::file_size(shard) == 8 && !fs::exists(dst / (filename(2) + ".tmp")));
        write(manifest, good);
        write(shard, original);
        write(dst / index_name, bytes(dst / index_name) + " ");
        rejects([&] { (void)verify(dst); }, "index SHA-256");
    } else throw std::runtime_error("unknown test");
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "fixture") generate(argv[2]);
        else if (argc == 2) run(argv[1]);
        else return 2;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
