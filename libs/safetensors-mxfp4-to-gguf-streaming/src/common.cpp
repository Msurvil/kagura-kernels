#include "internal.hpp"

namespace mxpack::detail {

namespace {
constexpr auto table = [] {
    std::array<std::array<u32, 256>, 8> t{};
    for (unsigned i = 0; i < 256; ++i) {
        u32 v = i;
        for (unsigned j = 0; j < 8; ++j)
            v = (v >> 1) ^ ((v & 1) ? 0x82f63b78u : 0);
        t[0][i] = v;
    }
    for (unsigned k = 1; k < 8; ++k) {
        for (unsigned i = 0; i < 256; ++i) {
            u32 v = t[k - 1][i];
            t[k][i] = (v >> 8) ^ t[0][v & 255];
        }
    }
    return t;
}();
} // namespace

void Crc::update(View b) {
    u32 c = state_;
    while (b.size() >= 8) {
        u32 a = decode<u32>(b.data()) ^ c;
        u32 d = decode<u32>(b.data() + 4);
        c = table[7][a & 255] ^ table[6][(a >> 8) & 255] ^
            table[5][(a >> 16) & 255] ^ table[4][a >> 24] ^
            table[3][d & 255] ^ table[2][(d >> 8) & 255] ^
            table[1][(d >> 16) & 255] ^ table[0][d >> 24];
        b = b.subspan(8);
    }
    for (auto v : b)
        c = (c >> 8) ^ table[0][(c ^ std::to_integer<u32>(v)) & 255];
    state_ = c;
}

void seek_read(std::istream& f, u64 offset) {
    require(offset <= max_offset && bool(f.seekg(static_cast<std::streamoff>(offset))),
            "input seek failed");
}

void seek_write(std::ostream& f, u64 offset) {
    require(offset <= max_offset && bool(f.seekp(static_cast<std::streamoff>(offset))),
            "output seek failed");
}

void read_all(std::istream& f, Bytes buf) {
    require(buf.size() <= std::numeric_limits<std::streamsize>::max() &&
            bool(f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()))),
            "read failed or truncated file");
}

void write_all(std::ostream& f, View buf) {
    require(buf.size() <= std::numeric_limits<std::streamsize>::max() &&
            bool(f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()))),
            "write failed");
}

void flush(std::ostream& f) { require(bool(f.flush()), "flush failed"); }

u64 file_bytes(const fs::path& path) {
    require(fs::is_regular_file(path), "expected a regular file");
    auto n = fs::file_size(path);
    require(n <= max_offset, "file too large");
    return n;
}

} // namespace mxpack::detail

namespace mxpack {
std::uint32_t crc32c(std::span<const std::byte> bytes) {
    detail::Crc c;
    c.update(bytes);
    return c.value();
}
} // namespace mxpack
