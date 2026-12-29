#include "support.hpp"

int main() {
    using namespace stgguf;
    test::Dir dir("bounds");
    const auto out = dir / "o";
    const auto src = dir / "i";
    test::Paths paths{src};
    auto run = [&] { (void)stgguf::convert(paths, out); };
    test::rejects([&] { (void)stgguf::convert({}, out); });
    test::rejects([&] { (void)stgguf::convert(test::Paths(max_shards + 1, src), out); });
    for (auto n : {0ULL, 1ULL, 1000ULL, 0xffffffffffffffffULL}) {
        test::write_file(src, test::le(n) + "{");
        test::rejects(run);
    }
    test::write_file(src, test::le(64, 7));
    test::rejects(run);
    test::rejects([] { (void)byte_count(DType::f32, UINT64_MAX / 4 + 1); });
    test::check(byte_count(DType::f32, UINT64_MAX / 4) == UINT64_MAX - 3);
    test::rejects([] { (void)byte_count(DType::mxfp8, 33); });

    auto header = "{" + test::field(std::string(64, 'a'), "I8", "1", 0, 1) + "}";
    header.resize(max_header_bytes, ' ');
    test::shard(src, header, "x");
    run();
    test::shard(src, header + " ", "x");
    test::rejects(run);
    test::shard(src, "{" + test::field(std::string(65, 'b'), "I8", "1", 0, 1) + "}", "x");
    test::rejects(run);
    test::shard(src, "{" + test::field("x", "BF16", "2,16", 0, 64) + "}", std::string(64, 0));
    for (auto target : {Target::q8_0, Target::mxfp8})
        test::rejects([&] { (void)stgguf::convert(paths, out, {target}); });
    auto original = test::read_file(src);
    test::rejects([&] { (void)stgguf::convert(paths, src); });
    test::check(test::read_file(src) == original);
    auto sidecar = dir / "other.part";
    test::write_file(sidecar, original);
    test::rejects([&] { (void)stgguf::convert(test::Paths{sidecar}, dir / "other"); });
    test::check(test::read_file(sidecar) == original);

    header = "{";
    for (std::size_t i = 0; i <= max_tensors; ++i) {
        if (i) header += ',';
        header += test::field(std::to_string(i), "U8", "1", i, i + 1);
    }
    test::shard(src, header + "}", std::string(max_tensors + 1, 'x'));
    test::rejects(run);
    header.resize(header.rfind(",\"" + std::to_string(max_tensors) + "\""));
    test::shard(src, header + "}", std::string(max_tensors, 'x'));
    auto result = stgguf::convert(paths, out, {Target::preserve, 0});
    test::check(!result.complete && result.peak_buffer_bytes <= memory_limit);
}
