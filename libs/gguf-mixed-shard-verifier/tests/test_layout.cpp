#include "test.hpp"

namespace test {

void cases() {
    using gsv::Code;
    fixture::TempDir dir;
    const auto path = dir.path / "layout.gguf";
    const auto file = fixture::generate(path, {{"a", {16}, 0}, {"b", {16}, 0}});
    const auto read = [&] { return gsv::inspect(path); };
    const auto sector = [&] { return gsv::inspect(path, {true}); };
    CHECK(read().shards.front().data_offset == file.data_start);
    CHECK(std::filesystem::file_size(path) == file.data_start + 128);
    test::rejects(Code::sector, sector);
    const auto offset = [&](std::size_t i, fixture::U64 pos) {
        fixture::patch(path, file.offset_fields[i], pos, 8);
    };
    offset(1, 32);
    test::rejects(Code::overlap, read);
    offset(1, 63);
    test::rejects(Code::alignment, read);
    offset(1, 96);
    test::rejects(Code::truncated, read);
    offset(1, UINT64_MAX - 31);
    test::rejects(Code::truncated, read);

    // Reverse descriptors in physical order, with exactly touching boundaries.
    offset(0, 64);
    offset(1, 0);
    CHECK(read().shards.front().tensors.front().name == "b");
    std::filesystem::resize_file(path, file.data_start + 127);
    test::rejects(Code::truncated, read);
    std::filesystem::resize_file(path, file.data_start - 1);
    test::rejects(Code::truncated, read);

    // Absolute sector starts can be valid with non-sector relative offsets.
    std::filesystem::resize_file(path, 8192 + 64);
    offset(0, 4096 - file.data_start);
    offset(1, 8192 - file.data_start);
    CHECK(sector().shards.front().tensors.size() == 2);
    offset(1, 8192 - file.data_start - 32);
    test::rejects(Code::sector, sector);
    CHECK(read().shards.front().tensors.size() == 2);
    fixture::generate(path, {{"a", {1}, 24}}, {}, 4096);
    CHECK(sector().shards.front().file_bytes == 4097);
}

} // namespace test

int main() { return test::run(test::cases); }
