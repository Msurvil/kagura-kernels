#include "test.hpp"

namespace test {
void run() {
    fails([] { RowRepacker engine(0); });
    fails([] { RowRepacker engine(RowRepacker::max_workspace + 1); });
    RowRepacker engine(2048);
    Memory codes(pattern(32 * 131)), scales(pattern(131)), out(pattern(11));
    const auto before = out.data;
    fails([&] { engine.pack({codes}, {scales}, out, {131, 32}, {4096}); });
    fails([&] { engine.pack({codes, UINT64_MAX}, {scales}, out, {131, 32}); });
    fails([&] { engine.pack({codes, 1}, {scales}, out, {131, 32}); });
    fails([&] { engine.pack({codes}, {scales, 1}, out, {131, 32}); });
    CHECK(out.data == before);

    codes.fail_read = 2;
    fails([&] { engine.pack({codes}, {scales}, out, {131, 32}); });
    CHECK(codes.reads == 2);
    fails([&] { RowReader invalid(out); });
    codes.fail_read = 0;
    out.fail_write = out.writes + 2;
    fails([&] { engine.pack({codes}, {scales}, out, {131, 32}); });
    out.fail_write = 0;
    auto h = engine.pack({codes}, {scales}, out, {131, 32});
    Memory c, s;
    fails([&] { engine.unpack(out, c, c); });
    out.fail_read = out.reads + 3;
    fails([&] { engine.unpack(out, c, s); });
    out.fail_read = 0;
    engine.unpack(out, c, s);
    CHECK(c.data == codes.data && s.data == scales.data);

    Data scratch(4096);
    auto rejects = [&] {
        fails([&] { RowReader(out).verify(scratch); });
        fails([&] { engine.unpack(out, c, s); });
    };
    const auto valid = out.data;
    for (const auto length : {0u, 63u, 64u, 71u, 4096u, 8447u, 8449u}) {
        out.data = valid;
        out.resize(length);
        rejects();
    }
    out.data = valid;
    out.data[64 + 32] ^= std::byte{8};
    rejects();
    out.data = valid;
    out.data[64 + 33] = std::byte{1};
    h.payload_crc32c = crc32c(Bytes{out.data}.subspan(64));
    out.write_at(0, h.encode());
    rejects(); // Noncanonical padding even with a matching checksum.
    RowRepacker pages(16384);
    pages.pack({codes}, {scales}, out, {131, 32}, {4096});
    out.data[2048] = std::byte{0x42};
    fails([&] { RowReader(out).verify(scratch); });
    fails([&] { pages.unpack(out, c, s); });
}
} // namespace test
