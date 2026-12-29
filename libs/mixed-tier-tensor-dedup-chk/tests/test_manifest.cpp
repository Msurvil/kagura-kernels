#include "support.hpp"

using namespace test;

int main() {
    Files files;
    const std::string binary_name("a\0b", 3);
    const auto file = manifest({{"up", {32, 2}, 2, ramp(36)},
                                {binary_name, {}, 77, bytes("abc")},
                                {"empty", {0, 5}, 14, {}}}, 27);
    Archive archive(files.write(file));
    const auto index = archive.tensors();
    CHECK(index.size() == 3);
    CHECK(index[0].name == binary_name);
    CHECK(index[0].shape.empty());
    CHECK(index[0].dtype == 77);
    CHECK(index[0].offset == file.size() - 3);
    CHECK(index[1].name == "empty");
    CHECK(index[1].byte_length == 0);
    CHECK(index[2].name == "up");
    CHECK((index[2].shape == std::vector<std::uint64_t>{32, 2}));
    CHECK(index[2].byte_length == 36);
    CHECK(index[2].offset == file.size() - 39);
    Bytes data(36);
    archive.read_at(index[2].offset, data);
    CHECK(data == ramp(36));
    archive.read_at(archive.file_size(), {});
    rejects([&] { archive.read_at(archive.file_size() - 35, data); });
    rejects([&] { archive.read_at(UINT64_MAX, {}); });

    const auto empty = files.write(manifest({}));
    std::array archives{Archive(empty), Archive(empty)};
    Verifier verifier(2);
    Sink sink;
    const auto totals = verifier.verify(archives, sink);
    CHECK(totals == Stats{});
    CHECK(totals.dedup_ratio() == 0);
    rejects<std::invalid_argument>([&] { (void)verifier.verify(std::span(archives).first(1), sink); });
    rejects<std::invalid_argument>([&] { (void)Verifier(1).verify(archives, sink); });
}
