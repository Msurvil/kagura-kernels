#include "traj/shard.hpp"
#include "traj/dedup.hpp"
#include "bytes.hpp"

#include <algorithm>
#include <array>
#include <limits>

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(TRAJ_PORTABLE_CRC)
#define TRAJ_CRC_X86
#include <nmmintrin.h>
#endif

namespace traj {
namespace {
using detail::load;
using detail::store;
using U32 = std::uint32_t;
using U64 = std::uint64_t;
using View = std::string_view;
constexpr View magic = "TRAJPK01";
constexpr char zeros[64]{};
constexpr U64 header_size = 64, entry_size = 32;

constexpr auto make_table() {
    std::array<std::array<U32, 256>, 8> table{};
    for (U32 i = 0; i < 256; ++i) {
        U32 c = i;
        for (int bit = 0; bit < 8; ++bit)
            c = (c >> 1) ^ ((c & 1) ? 0x82f63b78U : 0U);
        table[0][i] = c;
    }
    for (unsigned row = 1; row < 8; ++row) {
        for (unsigned i = 0; i < 256; ++i) {
            U32 c = table[row - 1][i];
            table[row][i] = table[0][c & 255] ^ (c >> 8);
        }
    }
    return table;
}
constexpr auto crc_table = make_table();

U32 portable_crc(View bytes, U32 crc) {
    while (bytes.size() >= 8) {
        U64 x = load<U64>(bytes.data()) ^ crc;
        crc = 0;
        for (unsigned i = 0; i < 8; ++i)
            crc ^= crc_table[7 - i][(x >> (8 * i)) & 255];
        bytes.remove_prefix(8);
    }
    for (unsigned char c : bytes)
        crc = crc_table[0][(crc ^ c) & 255] ^ (crc >> 8);
    return crc;
}

#ifdef TRAJ_CRC_X86
__attribute__((target("sse4.2")))
U32 accelerated_crc(View bytes, U32 crc) {
    while (bytes.size() >= 8) {
        crc = static_cast<U32>(_mm_crc32_u64(crc, load<U64>(bytes.data())));
        bytes.remove_prefix(8);
    }
    for (unsigned char c : bytes) crc = _mm_crc32_u8(crc, c);
    return crc;
}
#endif

U64 padding(U64 n) { return (0 - n) & 63; }

Entry parse_entry(const char* p) {
    return {load<U64>(p), load<U64>(p+8), load<U64>(p+16), load<U32>(p+24), load<U32>(p+28)};
}

void require(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

void check_padding(View bytes) {
    require(bytes == View(zeros, bytes.size()), "invalid alignment padding");
}
} // namespace

U32 crc32c(View bytes, U32 previous) {
#ifdef TRAJ_CRC_X86
    static const auto update = __builtin_cpu_supports("sse4.2") ? accelerated_crc : portable_crc;
    return ~update(bytes, ~previous);
#else
    return ~portable_crc(bytes, ~previous);
#endif
}

Cleaning encode(std::span<const TurnView> turns, const Redactor& redactor,
                std::size_t tool_limit, std::string& payload) {
    payload.clear();
    Cleaning stats;
    for (auto [role, text] : turns) {
        auto start = payload.size();
        payload.resize(start + 5);
        payload[start] = static_cast<char>(role);
        stats.replacements += redactor.append(text, payload);
        auto length = payload.size() - start - 5;
        if (role == Role::tool_result && length > tool_limit) {
            length = tool_limit;
            while (length && (payload[start + 5 + length] & 0xc0) == 0x80) --length;
            payload.resize(start + 5 + length);
            ++stats.clamped;
        }
        require(length <= std::numeric_limits<U32>::max(), "turn exceeds binary format limit");
        store(payload.data() + start + 1, static_cast<U32>(length));
    }
    return stats;
}

std::vector<TurnView> decode(View payload) {
    std::vector<TurnView> turns;
    while (!payload.empty()) turns.push_back(detail::next_turn(payload));
    return turns;
}

ShardWriter::ShardWriter(const std::filesystem::path& path) {
    index_.reset(std::tmpfile());
    require(index_ != nullptr, "cannot create temporary index");
    file_.exceptions(std::ios::badbit | std::ios::failbit);
    file_.open(path, std::ios::binary | std::ios::trunc);
    file_.write(zeros, header_size);
}

void ShardWriter::append(View payload, U64 hash, U32 turns) {
    require(index_ && turns && payload.size() >= U64(turns) * 5, "invalid record or closed shard");
    char record[entry_size];
    store(record, offset_);
    store(record + 8, U64(payload.size()));
    store(record + 16, hash);
    store(record + 24, turns);
    store(record + 28, crc32c(payload));
    require(std::fwrite(record, entry_size, 1, index_.get()) == 1, "cannot write temporary index");
    index_crc_ = crc32c({record, entry_size}, index_crc_);
    auto pad = padding(payload.size());
    file_.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    if (pad) file_.write(zeros, static_cast<std::streamsize>(pad));
    offset_ += payload.size() + pad;
    ++count_;
}

void ShardWriter::finish() {
    require(index_ != nullptr, "shard already closed");
    require(std::fflush(index_.get()) == 0 && std::fseek(index_.get(), 0, SEEK_SET) == 0,
            "cannot rewind temporary index");
    char block[32768];
    for (U64 left = count_ * entry_size; left;) {
        auto size = static_cast<std::size_t>(std::min<U64>(left, sizeof(block)));
        require(std::fread(block, 1, size, index_.get()) == size, "cannot read temporary index");
        file_.write(block, static_cast<std::streamsize>(size));
        left -= size;
    }
    index_.reset();
    if (count_ % 2) file_.write(zeros, entry_size);
    char header[header_size]{};
    std::memcpy(header, magic.data(), magic.size());
    store(header + 8, offset_);
    store(header + 16, count_);
    store(header + 24, index_crc_);
    store(header + 60, crc32c({header, 60}));
    file_.seekp(0);
    file_.write(header, header_size);
    file_.close();
}

ShardReader::ShardReader(const std::filesystem::path& path) {
    file_.exceptions(std::ios::badbit | std::ios::failbit);
    file_.open(path, std::ios::binary | std::ios::ate);
    const auto size = static_cast<U64>(file_.tellg());
    file_.seekg(0);
    char header[header_size];
    file_.read(header, header_size);
    require(View(header, 8) == magic && crc32c({header, 60}) == load<U32>(header + 60),
            "bad shard header");
    index_ = load<U64>(header + 8);
    count_ = load<U64>(header + 16);
    require(index_ >= header_size && index_ <= size && !padding(index_) &&
            count_ <= (size - index_) / entry_size &&
            size - index_ == count_ * entry_size + padding(count_ * entry_size),
            "bad shard size");
    file_.seekg(static_cast<std::streamoff>(index_));
    U32 crc = 0;
    U64 next = header_size;
    char block[32768];
    for (U64 left = count_ * entry_size; left;) {
        auto n = static_cast<std::size_t>(std::min<U64>(left, sizeof(block)));
        file_.read(block, static_cast<std::streamsize>(n));
        crc = crc32c({block, n}, crc);
        for (std::size_t pos = 0; pos < n; pos += entry_size) {
            auto e = parse_entry(block + pos);
            require(e.offset == next && e.turns && e.length >= U64(e.turns) * 5 &&
                    e.length <= index_ - next, "bad record bounds");
            next += e.length + padding(e.length);
        }
        left -= n;
    }
    require(next == index_ && crc == load<U32>(header + 24), "bad index checksum or offset");
    if (count_ % 2) {
        file_.read(block, entry_size);
        check_padding({block, entry_size});
    }
}

Entry ShardReader::entry(U64 ordinal) {
    if (ordinal >= count_) throw std::out_of_range("record number out of range");
    file_.seekg(static_cast<std::streamoff>(index_ + ordinal * entry_size));
    char record[entry_size];
    file_.read(record, entry_size);
    return parse_entry(record);
}

std::span<const TurnView> ShardReader::read(U64 ordinal) {
    const auto e = entry(ordinal);
    const auto padded = e.length + padding(e.length);
    require(padded <= payload_.max_size(), "record too large for this platform");
    payload_.resize(static_cast<std::size_t>(padded));
    file_.seekg(static_cast<std::streamoff>(e.offset));
    file_.read(payload_.data(), static_cast<std::streamsize>(padded));
    auto n = static_cast<std::size_t>(e.length);
    check_padding(View(payload_).substr(n));
    payload_.resize(n);
    require(crc32c(payload_) == e.crc && content_hash(payload_) == e.hash, "bad payload checksum");
    turns_ = decode(payload_);
    require(turns_.size() == e.turns, "bad turn count");
    return turns_;
}
} // namespace traj
