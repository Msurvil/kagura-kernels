#include "inspect.hpp"
#include "internal.hpp"

#include <iostream>
#include <sstream>

namespace {
using namespace fixtures;

template<class F>
void reject(F fn, std::string_view reason = {}) {
    try {
        fn();
    } catch (const std::exception& e) {
        check(std::string_view(e.what()).find(reason) != std::string_view::npos,
              std::string("wrong error: ") + e.what());
        return;
    }
    throw std::runtime_error("expected rejection");
}

void roundtrip(const fs::path& dir) {
    small_model(dir);
    auto opts = indexed(dir);
    opts.buffer_bytes = 8192;
    opts.num_threads = 4;
    auto stats = repack(opts);
    check(stats.complete && stats.entries == 8 && stats.written == 8, "wrong totals");
    inspect(opts.output, all_entries());
    check(verify(opts.output) == 8, "verify count");
    auto list = direct(dir);
    list.num_threads = 1;
    repack(list);
    check(contents(list.output) == contents(opts.output), "nondeterministic output");
}

void subset(const fs::path& dir) {
    small_model(dir);
    auto opts = indexed(dir);
    opts.expert_id_whitelist = {2, 0};
    opts.layer_range = {1, 1};
    auto s = repack(opts);
    auto all = all_entries();
    check(s.entries == 4 && s.bytes_written == 2 * (7 + 1006) * 17, "wrong subset size");
    inspect(opts.output, {all[1], all[2], all[5], all[6]});
    opts.output = dir / "none.gguf";
    opts.expert_id_whitelist = {42};
    reject([&] { repack(opts); }, "no matching");
    check(!fs::exists(opts.output), "empty selection published");
}

void ordering(const fs::path& dir) {
    small_model(dir);
    auto opts = direct(dir);
    opts.layer_order = {2, 1};
    opts.expert_order = {2, 0};
    repack(opts);
    auto a = all_entries();
    inspect(opts.output, {a[7], a[5], a[6], a[1], a[2], a[3], a[4], a[0]});
}

void formats(const fs::path& dir) {
    const std::string grouped = "layer_0.experts.proj.weight";
    const std::string rows = "layer_1.experts.linear.weight";
    generate(dir, {
        {grouped + "_packed", "F4", "2,3,32", 96, 3},
        {rows, "F8_E4M3FN", "2,64", 128, 31}
    }, {
        {grouped + "_scale", "E8M0", "2,3", 6, 11},
        {rows + "_scale", "U8", "2,2", 4, 26}
    });
    auto opts = indexed(dir);
    opts.expert_id_whitelist = {1};
    repack(opts);
    inspect(opts.output, {
        {grouped + "_packed", 0, 1, 16, 3, 3, 3, 11},
        {rows, 1, 1, 32, 2, 2, 31, 26}
    });
}

void pipeline_errors(const fs::path& dir) {
    small_model(dir);
    auto opts = direct(dir);
    opts.num_threads = 4;
    opts.buffer_bytes = 8192;
    auto plan = mxpack::detail::plan_inputs(opts);
    Stats stats;
    std::vector<u32> crcs;
    auto stream = [&](std::ostream& log) {
        std::ofstream output(opts.output, std::ios::binary);
        mxpack::detail::stream_entries(plan, opts, stats, output, log, crcs);
    };
    // Fail the ordered writer while workers can be waiting for free slots.
    std::ostream broken(nullptr);
    reject([&] { stream(broken); }, "write failed");
    check(crcs.empty(), "failed journal write committed an entry");
    // Simulate a short read between planning and starting the I/O workers.
    fs::resize_file(dir / "a.safetensors", 8);
    std::ostringstream log;
    reject([&] { stream(log); }, "read failed");
    check(crcs.empty() && log.str().empty(), "bad read committed an entry");
}

void resume(const fs::path& dir) {
    small_model(dir);
    auto opts = indexed(dir);
    auto journal = dir / "packed.gguf.journal";
    auto partial = dir / "packed.gguf.partial";
    opts.stop_after = 3;
    auto first = repack(opts);
    check(!first.complete && first.written == 3 && !fs::exists(opts.output) &&
          fs::exists(journal) && fs::exists(partial), "checkpoint not preserved");
    reject([&] { repack(opts); }, "checkpoint exists");
    std::ofstream(journal, std::ios::binary | std::ios::app) << "torn";
    std::ofstream(partial, std::ios::binary | std::ios::app) << "unfinished data";
    opts.resume = true;
    opts.num_threads = 3;
    opts.buffer_bytes = 16384;
    opts.expert_order = {2};
    reject([&] { repack(opts); }, "plan changed");
    opts.expert_order.clear();
    auto second = repack(opts);
    check(second.resumed == 3 && second.written == 3 && !second.complete, "resume prefix wrong");
    opts.stop_after.reset();
    auto third = repack(opts);
    check(third.complete && third.resumed == 6 && third.written == 2 &&
          third.bytes_written == 1006 * 17 + 128 * 33, "finished entries repacked");
    check(!fs::exists(partial) && !fs::exists(journal), "checkpoint cleanup failed");
    auto reference = direct(dir);
    repack(reference);
    check(contents(opts.output) == contents(reference.output), "resumed bytes differ");
}

void flip(const fs::path& file, std::streamoff offset) {
    std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
    f.seekg(offset);
    auto c = f.get();
    check(c != EOF, "invalid mutation offset");
    f.seekp(offset);
    f.put(static_cast<char>(c ^ 1));
    check(bool(f), "mutation failed");
}

void corruption(const fs::path& dir) {
    small_model(dir);
    auto opts = indexed(dir);
    opts.stop_after = 2;
    repack(opts);
    auto log = dir / "packed.gguf.journal";
    auto data = dir / "packed.gguf.partial";
    opts.resume = true;
    opts.stop_after.reset();
    flip(log, 24);
    reject([&] { repack(opts); }, "journal record");
    flip(log, 24);
    flip(data, 4100);
    reject([&] { repack(opts); }, "payload CRC32C");
    flip(data, 4100);
    auto shard = dir / "a.safetensors";
    auto stamp = fs::last_write_time(shard);
    fs::last_write_time(shard, stamp - std::chrono::seconds(30));
    reject([&] { repack(opts); }, "plan changed");
    fs::last_write_time(shard, stamp);
    repack(opts);
    for (auto [position, reason] : std::vector<std::pair<int, std::string>>{
             {4096, "payload CRC32C"}, {8191, "padding"}, {4, "GGUF v3"}}) {
        flip(opts.output, position);
        reject([&] { verify(opts.output); }, reason);
        flip(opts.output, position);
    }
    auto pos = contents(opts.output).find(down);
    check(pos != std::string::npos, "no weight name");
    flip(opts.output, static_cast<std::streamoff>(pos));
    reject([&] { verify(opts.output); }, "header CRC32C");
    flip(opts.output, static_cast<std::streamoff>(pos));
    fs::resize_file(opts.output, fs::file_size(opts.output) - 1);
    reject([&] { verify(opts.output); }, "length mismatch");
}

void raw(const fs::path& file, std::string_view header, u64 bytes) {
    std::ofstream f(file, std::ios::binary);
    prefix(f, header.size());
    f << header << std::string(bytes, 'x');
}

Options single(const fs::path& dir) {
    Options o;
    o.shards = {dir / "bad.safetensors"};
    o.output = dir / "test.gguf";
    return o;
}

void malformed(const fs::path& dir) {
    auto opts = single(dir);
    auto file = opts.shards.front();
    for (auto [header, error] : std::vector<std::pair<std::string, std::string>>{
        {R"({"x":)", "syntax"},
        {R"({"x":{"dtype":"U8","dtype":"F8","shape":[1],"data_offsets":[0,1]}})", "duplicate"},
        {R"({"x":{"dtype":"U8","shape":[01],"data_offsets":[0,1]}})", "syntax"},
        {R"({"x":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})", "hole"},
        {R"({"x":{"dtype":"U8","shape":[2],"data_offsets":[0,3]}})", "extent"},
        {R"({"x":{"dtype":"U8","shape":[2],"data_offsets":[0,1]}})", "byte count"},
        {R"({"x":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"y":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})", "overlap"},
        {R"({"x":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}trash)", "trailing"},
        {R"({"\uDC00":{}})", "unicode"}
    }) {
        raw(file, header, 2);
        reject([&] { repack(opts); }, error);
    }
    shard(file, {{up + "_packed", "U8", "16", 16, 0}});
    reject([&] { repack(opts); }, "missing");
    shard(file, {{up + "_packed", "U8", "2,16", 32, 0}, {up + "_scale", "U8", "1,2", 2, 0}});
    reject([&] { repack(opts); }, "incompatible");
    shard(file, {{up + "_packed", "U8", "17", 17, 0}, {up + "_scale", "U8", "1", 1, 0}});
    reject([&] { repack(opts); }, "32 MX");
    check(!fs::exists(dir / "test.gguf.partial"), "invalid input left output");
}

void memory(const fs::path& dir) {
    large_model(dir, 65536);
    auto opts = indexed(dir);
    opts.buffer_bytes = 65536;
    opts.num_threads = 4;
    auto stats = repack(opts);
    check(stats.pool_bytes == opts.buffer_bytes && stats.peak_in_flight <= 8 &&
          stats.peak_in_flight >= 1 && stats.bytes_written == 17 * 1024 * 1024,
          "streaming ring exceeded budget");
    opts.output = dir / "oversized.gguf";
    opts.buffer_bytes = 257u << 20;
    reject([&] { repack(opts); }, "buffer pool");
}

// A single stacked tensor exceeds 2 GiB. Only the final expert is requested.
void sparse(const fs::path& dir) {
    constexpr u64 blocks = 2049ull * 65536;
    auto opts = single(dir);
    const auto file = opts.shards.front();
    auto header = "{" + field({up + "_packed", "U8", "2049,1,1048576", blocks * 16, 0}, 0) +
                  "," + field({up + "_scale", "U8", "2049,1,65536", blocks, 0}, blocks * 16) + "}";
    raw(file, header, 0);
    fs::resize_file(file, 8 + header.size() + blocks * 17);
    flip(file, static_cast<std::streamoff>(8 + header.size() + (1ull << 31)));
    opts.expert_id_whitelist = {2048};
    opts.buffer_bytes = 8192;
    auto stats = repack(opts);
    check(stats.bytes_written == 65536 * 17 && stats.written == 1, "bad sparse selection");
    auto result = contents(opts.output);
    check(result.at(4097) == 1, "seek above 2 GiB failed");
}

void index_test(const fs::path& dir) {
    small_model(dir);
    auto opts = indexed(dir);
    auto index = contents(opts.index);
    auto put = [&](const std::string& data) { std::ofstream(opts.index, std::ios::binary) << data; };
    auto bad = index;
    bad.replace(bad.find("a.safetensors"), 1, "b");
    put(bad);
    reject([&] { repack(opts); }, "weight_map");
    put(index.substr(0, index.size() - 2) + R"(,"extra":"a.safetensors"}})");
    reject([&] { repack(opts); }, "missing indexed");
    put(R"({"weight_map":{"x":"../file"}})");
    reject([&] { repack(opts); }, "traversal");
    put(R"({"weight_map":{}})");
    reject([&] { repack(opts); }, "empty");
    auto list = direct(dir);
    list.shards.push_back(list.shards.front());
    reject([&] { repack(list); }, "duplicate tensor");
}

void overflow(const fs::path& dir) {
    auto opts = single(dir);
    auto file = opts.shards.front();
    for (auto s : {
        R"({"x":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,1]}})",
        R"({"x":{"data_offsets":[0,18446744073709551615]}})",
        R"({"x":{"shape":[18446744073709551616]}})"
    }) {
        raw(file, s, 1);
        reject([&] { repack(opts); }, "overflow");
    }
    {
        std::ofstream f(file, std::ios::binary);
        prefix(f, UINT64_MAX);
    }
    reject([&] { repack(opts); }, "overflow");
}

void crc_test(const fs::path&) {
    check(crc32c({}) == 0, "empty CRC");
    std::string v = "123456789";
    check(crc32c(std::as_bytes(std::span(v))) == 0xe3069283, "Castagnoli check vector");
    std::array<std::byte, 32> zeros{};
    check(crc32c(zeros) == 0x8a9136aa, "32-byte CRC");
}

void failures(const fs::path& dir) {
    small_model(dir);
    auto opts = indexed(dir);
    opts.num_threads = 0;
    reject([&] { repack(opts); }, "threads");
    opts.num_threads = 33;
    reject([&] { repack(opts); }, "threads");
    opts.num_threads = 1;
    opts.layer_range = {2, 0};
    reject([&] { repack(opts); }, "range");
    opts.layer_range.reset();
    opts.expert_order = {0, 0};
    reject([&] { repack(opts); }, "duplicate");
    opts.expert_order.clear();
    opts.stop_after = 0;
    check(!repack(opts).complete, "expected pause");
    opts.resume = true;
    opts.stop_after.reset();
    check(repack(opts).complete, "zero-entry resume failed");
    reject([&] { repack(opts); }, "already exists");
}

} // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 2, "expected test name");
        std::string test(argv[1]);
        if (test == "fixture") {
            small_model(".");
            return 0;
        }
        using Test = void(*)(const fs::path&);
        const std::map<std::string, Test> tests = {
            {"formats", formats}, {"pipeline_errors", pipeline_errors},
            {"roundtrip", roundtrip}, {"subset", subset}, {"ordering", ordering},
            {"resume", resume}, {"corruption", corruption}, {"malformed", malformed},
            {"memory", memory}, {"sparse", sparse}, {"index", index_test},
            {"overflow", overflow}, {"crc32c", crc_test}, {"failures", failures}
        };
        Directory dir(test);
        tests.at(test)(dir.path);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Test failure: " << e.what() << '\n';
        return 1;
    }
}
