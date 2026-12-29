#include "files.hpp"

namespace test {
void run() {
    Directory dir;
    const auto input = dir / "regions";
    const auto packed = dir / "rows.mxr";
    const auto a = dir / "codes";
    const auto b = dir / "scales";
    const auto bytes = pattern(71 + 123 * 528 + 9);
    const auto old = pattern(11);
    const auto meta = pattern(4, 27);
    save(input, bytes);
    save(packed, old);
    RowRepacker engine(32768);
    FileRegion c{input, 71}, s{input, 71 + 123 * 512};
    fails([&] { engine.pack_files(c, s, packed, {124, 512}); });
    fails([&] { engine.pack_files(c, s, input, {123, 512}); });
    CHECK(load(packed) == old && load(input) == bytes);
    auto result = engine.pack_files(c, s, packed, {123, 512}, {4096, meta});
    CHECK(result.rows_reused == 0);
    CHECK(result.header.metadata_size == 4);
    {
        FileSource file(packed);
        RowReader reader(file);
        Data buf(4096);
        reader.verify(buf);
        const auto row = reader.read_row(122, buf);
        CHECK(equal(row.codes, Bytes{bytes}.subspan(71 + 122 * 512, 512)));
        CHECK(equal(row.scales, Bytes{bytes}.subspan(71 + 123 * 512 + 122 * 16, 16)));
        file.read_at(result.header.metadata_offset, Buffer{buf}.first(4));
        CHECK(equal(Bytes{buf}.first(4), meta));
        fails([&] { file.read_at(file.size() - 1, buf); });
        fails([&] { file.read_at(UINT64_MAX, buf); });
    }

    fails([&] { engine.unpack_files(packed, a, dir / "./codes"); });
    fails([&] { engine.unpack_files(packed, a, packed); });
    fails([&] { engine.unpack_files(packed, a, dir.path); });
    CHECK(!fs::exists(a));

    const auto original = load(packed);
    auto damaged = original;
    damaged[4096 + 512] ^= std::byte{1};
    save(packed, damaged);
    save(a, old);
    save(b, old);
    fails([&] { engine.unpack_files(packed, a, b); });
    CHECK(load(a) == old && load(b) == old);
    fs::resize_file(packed, original.size() - 1);
    fails([&] { engine.unpack_files(packed, a, b); });
    CHECK(load(a) == old && load(b) == old);
    save(packed, original);
    engine.unpack_files(packed, a, b);
    CHECK(equal(load(a), Bytes{bytes}.subspan(71, 123 * 512)));
    CHECK(equal(load(b), Bytes{bytes}.subspan(71 + 123 * 512, 123 * 16)));
    CHECK(std::distance(fs::directory_iterator(dir.path), fs::directory_iterator{}) == 4);
}
} // namespace test
