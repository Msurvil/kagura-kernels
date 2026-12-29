#include "test.hpp"

namespace test {
namespace {
constexpr std::uint64_t rows = 524289;
constexpr std::uint32_t dim = 4096;
constexpr std::uint32_t groups = dim / 32;
constexpr std::uint32_t stride = dim + groups;
constexpr std::size_t cap = 4u << 20;
constexpr std::uint64_t base = (1ull << 34) + 117;
constexpr std::size_t per_bank = cap / (4 * stride);

void stamp(std::byte* out, std::uint64_t row, std::uint32_t width) {
    const auto value = row * 257 + width;
    std::memcpy(out, &value, sizeof(value));
    out[width - 1] = static_cast<std::byte>(row & 255);
}
void check_stamp(const std::byte* in, std::uint64_t row, std::uint32_t width) {
    std::uint64_t value{};
    std::memcpy(&value, in, sizeof(value));
    CHECK(value == row * 257 + width);
    CHECK(in[width - 1] == static_cast<std::byte>(row & 255));
}

// Track sequential offsets and the alternating bank addresses without
// materializing the table, a vector of indices, or a request log.
struct Generated final : Source {
    std::uint32_t width;
    mutable std::size_t calls = 0;
    mutable std::uint64_t next = 0;
    mutable std::array<const std::byte*, 2> seen{};
    explicit Generated(std::uint32_t w) : width(w) {}
    std::uint64_t size() const override { return base + rows * width; }
    void read_at(std::uint64_t offset, Buffer dest) const override {
        CHECK(offset == base + next * width);
        CHECK(dest.size() % width == 0 && dest.size() <= per_bank * width);
        auto& bank = seen[calls++ % 2];
        if (bank && dest.size() == per_bank * width) CHECK(bank == dest.data());
        if (!bank) bank = dest.data();
        std::memset(dest.data(), 0, dest.size());
        for (std::size_t i = 0; i < dest.size(); i += width)
            stamp(dest.data() + i, next++, width);
    }
};

struct VirtualFile final : Sink, Source {
    HeaderBytes header{};
    std::uint64_t written = 0;
    std::uint64_t length = 0;
    std::uint64_t size() const override { return length; }
    void resize(std::uint64_t n) override { length = n; }
    void write_at(std::uint64_t offset, Bytes bytes) override {
        if (!offset) {
            CHECK(bytes.size() == header_bytes);
            std::copy(bytes.begin(), bytes.end(), header.begin());
            return;
        }
        CHECK(offset == header_bytes + written * stride);
        CHECK(bytes.size() % stride == 0 && bytes.size() <= per_bank * stride);
        for (std::size_t i = 0; i < bytes.size(); i += stride) {
            check_stamp(bytes.data() + i, written, dim);
            check_stamp(bytes.data() + i + dim, written, groups);
            ++written;
        }
    }
    void read_at(std::uint64_t offset, Buffer dest) const override {
        if (!offset) {
            CHECK(dest.size() == header_bytes);
            std::copy(header.begin(), header.end(), dest.begin());
            return;
        }
        CHECK((offset - header_bytes) % stride == 0);
        CHECK(dest.size() % stride == 0 && dest.size() <= per_bank * stride);
        auto row = (offset - header_bytes) / stride;
        std::memset(dest.data(), 0, dest.size());
        for (std::size_t i = 0; i < dest.size(); i += stride) {
            stamp(dest.data() + i, row, dim);
            stamp(dest.data() + i + dim, row++, groups);
        }
    }
};

struct Checked final : Sink {
    std::uint32_t width;
    std::uint64_t next = 0;
    explicit Checked(std::uint32_t w) : width(w) {}
    void resize(std::uint64_t n) override { CHECK(n == rows * width); }
    void write_at(std::uint64_t offset, Bytes bytes) override {
        CHECK(offset == next * width);
        CHECK(bytes.size() % width == 0 && bytes.size() <= per_bank * width);
        for (std::size_t i = 0; i < bytes.size(); i += width)
            check_stamp(bytes.data() + i, next++, width);
    }
};
} // namespace

void run() {
    RowRepacker engine(cap);
    Generated c(dim), s(groups);
    VirtualFile file;
    engine.pack({c, base}, {s, base}, file, {rows, dim});
    CHECK(engine.workspace_bytes() == cap);
    CHECK(c.next == rows && s.next == rows && file.written == rows);
    CHECK(c.calls == (rows + per_bank - 1) / per_bank);
    CHECK(s.calls == c.calls);
    CHECK(c.seen[0] != c.seen[1] && s.seen[0] != s.seen[1]);
    CHECK(file.length == header_bytes + rows * stride && file.length > (2ull << 30));
    Checked a(dim), b(groups);
    engine.unpack(file, a, b);
    CHECK(a.next == rows && b.next == rows);
}
} // namespace test
