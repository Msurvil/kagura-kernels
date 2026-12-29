#include "test.hpp"

namespace test {
namespace {
struct Sparse : Source {
    Header h = Header::make({(1ull << 33) + 7, 64}, 4096);
    mutable std::uint64_t offset_seen{};
    std::uint64_t size() const override { return h.file_size(); }
    void read_at(std::uint64_t offset, Buffer bytes) const override {
        offset_seen = offset;
        if (!offset) {
            const auto b = h.encode();
            std::copy(b.begin(), b.end(), bytes.begin());
        } else {
            std::fill(bytes.begin(), bytes.end(), std::byte{0x7f});
        }
    }
};
} // namespace

void run() {
    Memory c(pattern(101 * 96)), s(pattern(101 * 3, 71)), file;
    RowRepacker engine(4096);
    engine.pack({c}, {s}, file, {101, 96});
    const RowReader reader(file);
    CHECK(file.reads == 1);
    Data scratch(129, std::byte{0xa7});
    for (std::size_t i = 0; i < 202; ++i) {
        const auto index = (i * 67) % 101;
        const auto row = reader.read_row(index, scratch);
        CHECK(file.reads == i + 2);
        CHECK(file.last_offset == 64 + index * 128);
        CHECK(file.last_size == 99);
        CHECK(equal(row.codes, Bytes{c.data}.subspan(index * 96, 96)));
        CHECK(equal(row.scales, Bytes{s.data}.subspan(index * 3, 3)));
        CHECK(scratch[99] == std::byte{0xa7});
    }
    const auto reads = file.reads;
    fails<std::out_of_range>([&] { (void)reader.read_row(101, scratch); });
    fails<std::out_of_range>([&] { (void)reader.read_row(UINT64_MAX, scratch); });
    fails<std::length_error>([&] { (void)reader.read_row(1, Buffer{scratch}.first(98)); });
    fails<std::length_error>([&] { reader.verify(Buffer{scratch}.first(127)); });
    CHECK(file.reads == reads);
    reader.verify(scratch);
    CHECK(file.reads == reads + 101);

    Sparse sparse;
    const RowReader wide(sparse);
    auto row = wide.read_row((1ull << 33) + 6, scratch);
    CHECK(sparse.offset_seen == sparse.size() - 4096);
    CHECK(row.scales.size() == 2 && row.codes[63] == std::byte{0x7f});
}
} // namespace test
