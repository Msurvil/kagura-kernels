#pragma once

#include "mxpack/repack.hpp"

#include <array>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace mxpack::detail {

namespace fs = std::filesystem;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using Bytes = std::span<std::byte>;
using View = std::span<const std::byte>;
constexpr u64 sector = 4096;
constexpr u32 shared = UINT32_MAX;
constexpr std::size_t max_entries = 262144;
constexpr std::size_t max_shards = 4096;
constexpr std::size_t max_name = 512;
constexpr std::size_t max_text = 32 << 20;
constexpr std::size_t max_header = 64 << 20;
constexpr std::size_t verify_buffer = 1 << 20;
constexpr u64 max_offset = std::numeric_limits<std::streamoff>::max();
static_assert(sizeof(std::size_t) >= 8, "Use a 64-bit target for large files");

inline void require(bool ok, std::string_view message) {
    if (!ok) throw std::runtime_error(std::string(message));
}

inline u64 add(u64 a, u64 b) {
    require(b <= UINT64_MAX - a, "integer addition overflow");
    return a + b;
}

inline u64 mul(u64 a, u64 b) {
    require(!b || a <= UINT64_MAX / b, "integer multiplication overflow");
    return a * b;
}

inline u64 aligned(u64 n) { return add(n, sector - 1) & ~(sector - 1); }

template<class UInt>
void encode(std::byte* dst, UInt n) {
    for (std::size_t i = 0; i < sizeof(UInt); ++i)
        dst[i] = std::byte((n >> (8 * i)) & 255);
}

template<class UInt>
UInt decode(const std::byte* src) {
    UInt result = 0;
    for (std::size_t i = 0; i < sizeof(UInt); ++i)
        result |= UInt(std::to_integer<unsigned>(src[i])) << (8 * i);
    return result;
}

inline View as_view(std::string_view s) { return std::as_bytes(std::span(s)); }

class Crc {
    u32 state_ = UINT32_MAX;
public:
    void update(View bytes);
    void number(u64 n) {
        std::array<std::byte, 8> b;
        encode(b.data(), n);
        update(b);
    }
    void text(std::string_view s) {
        number(s.size());
        update(as_view(s));
    }
    u32 value() const { return ~state_; }
};

void seek_read(std::istream& f, u64 offset);
void seek_write(std::ostream& f, u64 offset);
void read_all(std::istream& f, Bytes buf);
void write_all(std::ostream& f, View buf);
void flush(std::ostream& f);
u64 file_bytes(const fs::path& path);

struct Shard {
    fs::path path;
    u64 size;
    fs::file_time_type mtime;
};

struct Source {
    std::string name, dtype, shape;
    std::size_t weight_file, scale_file;
};

struct Entry {
    std::size_t source;
    u32 layer, expert;
    u64 weight_offset, scale_offset;
    u64 blocks;
    u32 width; // Packed weight bytes per E8M0 scale
    u64 offset = 0; // Relative to GGUF data
    u64 size() const { return mul(blocks, width + 1); }
};

struct Plan {
    std::vector<Shard> shards;
    std::vector<Source> sources;
    std::vector<Entry> entries;
    u32 fingerprint = 0;
    u64 data_start = 0;
};

void stream_entries(const Plan& plan, const Options& options, Stats& stats,
                    std::ostream& output, std::ostream& journal, std::vector<u32>& crcs);
void checkpoint(std::ostream& journal, std::size_t index, u32 crc);

Plan plan_inputs(const Options& options);
void check_inputs(const Plan& plan);

// The header is immutable except for the checksum array and header checksum.
struct Header {
    std::vector<std::byte> bytes;
    std::size_t checksums;
    std::size_t header_crc;
    void finish(std::span<const u32> crcs);
};
Header make_header(Plan& plan);
std::size_t verify_gguf(const fs::path& path, std::size_t scratch_size);
void check_payload(std::istream& f, u64 size, u32 expected, Bytes scratch);

} // namespace mxpack::detail
