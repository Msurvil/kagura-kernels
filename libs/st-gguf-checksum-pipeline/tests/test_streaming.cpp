#include "support.hpp"

int main() {
    test::Dir dir("streaming");
    const auto source = dir / "large";
    constexpr std::uint64_t blocks = 129 * 1024 + 1;
    constexpr auto source_size = blocks * 128;
    static_assert(source_size > stgguf::memory_limit);
    const auto header = "{" + test::field("tensor", "F32", std::to_string(blocks) + ",32", 0, source_size) + "}";
    std::string block = test::f32(127);
    block.resize(128, 0);
    std::string quantized = test::le(0x3c00, 2) + test::le(127, 1);
    quantized.resize(34, 0);
    stgguf::Sha256 src_hash, dest_hash;
    {
        std::ofstream file(source, std::ios::binary);
        file << test::le(header.size()) << header;
        for (std::uint64_t i = 0; i < blocks; ++i) {
            file << block;
            src_hash.update(test::view(block));
            dest_hash.update(test::view(quantized));
        }
        file.close();
        test::check(file.good());
    }
    auto stats = stgguf::convert(test::Paths{source}, dir / "out", {stgguf::Target::q8_0});
    test::check(stats.complete && stats.peak_buffer_bytes <= 16 * 1024 * 1024);
    test::check(stats.source_bytes == source_size && stats.output_bytes == blocks * 34);
    auto row = test::read_file(dir / "out.ndjson");
    test::check(row.find(test::hex(src_hash.digest())) != row.npos);
    test::check(row.find(test::hex(dest_hash.digest())) != row.npos);
    auto base = test::fs::file_size(dir / "out") - (stats.output_bytes + 31) / 32 * 32;
    std::ifstream file(dir / "out", std::ios::binary);
    file.seekg(static_cast<std::streamoff>(base));
    std::string actual(34, ' ');
    for (std::uint64_t i = 0; i < blocks; ++i) {
        file.read(actual.data(), 34);
        test::check(file.good() && actual == quantized);
    }
}
