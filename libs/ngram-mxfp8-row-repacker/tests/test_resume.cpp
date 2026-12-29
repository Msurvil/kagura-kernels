#include "files.hpp"

namespace test {
void run() {
    Directory dir;
    auto c = dir / "codes";
    auto s = dir / "scales";
    auto dest = dir / "rows";
    auto part = dir / "rows.part";
    auto codes = pattern(200 * 96);
    auto scales = pattern(200 * 3, 78);
    auto old = pattern(21);
    const auto meta = pattern(57);
    save(c, codes);
    save(s, Bytes{scales}.first(86 * 3 + 2));
    save(dest, old);

    RowRepacker engine(2048);
    const auto resume = [&] {
        return engine.pack_files({c}, {s}, dest, {200, 96}, {64, meta}, PackMode::resumable);
    };
    fails(resume);
    CHECK(load(dest) == old);
    CHECK(fs::file_size(part) == 64 + 86 * 128);
    const auto saved = load(part);
    {
        FileSource partial(part);
        fails([&] { RowReader invalid(partial); });
    }

    save(s, scales);
    codes[27] ^= std::byte{16};
    save(c, codes);
    fails(resume);
    CHECK(load(part) == saved && load(dest) == old);
    codes[27] ^= std::byte{16};
    save(c, Bytes{codes}.first(85 * 96));
    fails(resume);
    CHECK(load(part) == saved);
    save(c, codes);

    // Simulate a partial final row. Only 85 full rows should be reused.
    fs::resize_file(part, saved.size() - 17);
    const auto result = resume();
    CHECK(result.rows_reused == 85);
    CHECK(!fs::exists(part));
    auto fresh = dir / "fresh";
    engine.pack_files({c}, {s}, fresh, {200, 96}, {64, meta});
    CHECK(load(dest) == load(fresh));
    fs::rename(dest, part);
    CHECK(resume().rows_reused == 200);
    CHECK(load(dest) == load(fresh));
    save(part, pattern(256));
    fails(resume);
    CHECK(load(part) == pattern(256));
    CHECK(load(dest) == load(fresh));
}
} // namespace test
