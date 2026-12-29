// SPDX-License-Identifier: MIT
#include "kld/store.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>

namespace kld {
namespace {
using Bytes = std::byte*;
using View = const std::byte*;
using Header = std::array<std::byte, header_bytes>;
constexpr char magic[] = "KLD64LE1";
constexpr std::uint32_t version = 1;
constexpr std::uint32_t max_shard_size = 65536;
constexpr std::size_t checksum_bytes = 4;

constexpr auto crc_table = [] {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < table.size(); ++i) {
        auto v = i;
        for (int j = 0; j < 8; ++j) v = (v >> 1) ^ ((v & 1u) ? 0x82f63b78u : 0u);
        table[i] = v;
    }
    return table;
}();

template<class UInt>
void put(Bytes dest, UInt value) {
    for (std::size_t j = 0; j < sizeof(UInt); ++j)
        dest[j] = static_cast<std::byte>((value >> (8 * j)) & 255u);
}

template<class UInt = std::uint32_t>
UInt get(View data) {
    UInt value = 0;
    for (std::size_t j = 0; j < sizeof(UInt); ++j)
        value |= static_cast<UInt>(std::to_integer<unsigned>(data[j])) << (8 * j);
    return value;
}

void encode(Bytes out, const Record& r) {
    for (const auto& e : r.top) {
        put(out, e.token_id);
        put(out + 4, e.fp16_logit);
        out += 6;
    }
    put(out, std::bit_cast<std::uint32_t>(r.full_logsumexp));
    put(out + 4, std::bit_cast<std::uint32_t>(r.tail_prob));
}

Record unpack(View in, std::uint32_t vocab) {
    Record r{};
    for (auto& e : r.top) {
        e = {get(in), get<std::uint16_t>(in + 4)};
        in += 6;
    }
    r.full_logsumexp = std::bit_cast<float>(get(in));
    r.tail_prob = std::bit_cast<float>(get(in + 4));
    validate(r, vocab);
    return r;
}

void check_layout(std::uint32_t vocab, std::uint32_t size) {
    if (vocab < top_k || size == 0 || size > max_shard_size)
        throw std::invalid_argument("invalid vocabulary or shard size");
}

// Offset of a shard boundary or end of file, including all preceding CRCs.
std::streamoff offset(std::uint64_t rows, std::uint32_t capacity) {
    constexpr auto limit = static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max());
    if (rows > (limit - header_bytes) / record_bytes)
        throw std::overflow_error("archive too large");
    const auto bytes = header_bytes + rows * record_bytes;
    const auto shards = rows / capacity + (rows % capacity != 0);
    if (shards > (limit - bytes) / checksum_bytes)
        throw std::overflow_error("too many shards");
    return static_cast<std::streamoff>(bytes + shards * checksum_bytes);
}

void write_bytes(std::ofstream& file, std::span<const std::byte> bytes) {
    file.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
}
void read_bytes(std::ifstream& file, std::span<std::byte> bytes) {
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

Header make_header(std::uint32_t vocab, std::uint32_t capacity, std::uint64_t rows) {
    Header h{};
    for (int i = 0; i < 8; ++i) h[i] = static_cast<std::byte>(magic[i]);
    put(h.data() + 8, version);
    put(h.data() + 12, static_cast<std::uint32_t>(header_bytes));
    put(h.data() + 16, static_cast<std::uint32_t>(record_bytes));
    put(h.data() + 20, vocab);
    put(h.data() + 24, capacity);
    put(h.data() + 28, static_cast<std::uint32_t>(top_k));
    put(h.data() + 32, rows);
    put(h.data() + 44, crc32c(std::span(h).first(44)));
    return h;
}
} // namespace

std::uint32_t crc32c(std::span<const std::byte> data) noexcept {
    std::uint32_t crc = UINT32_MAX;
    for (auto x : data) crc = crc_table[(crc ^ std::to_integer<unsigned>(x)) & 255] ^ (crc >> 8);
    return ~crc;
}

Writer::Writer(const std::filesystem::path& path, std::uint32_t vocab, std::uint32_t size)
    : vocab_(vocab), shard_size_(size) {
    check_layout(vocab_, shard_size_);
    shard_.reserve(record_bytes * shard_size_);
    file_.exceptions(std::ios::badbit | std::ios::failbit);
    file_.open(path, std::ios::binary | std::ios::trunc);
    write_bytes(file_, Header{});
}

void Writer::append(const Record& record) {
    if (!file_.is_open()) throw std::logic_error("writer is closed");
    validate(record, vocab_);
    const auto start = shard_.size();
    shard_.resize(start + record_bytes);
    encode(shard_.data() + start, record);
    ++count_;
    if (shard_.size() == shard_size_ * record_bytes) flush_shard();
}

void Writer::append(std::span<const Record> records) {
    for (const auto& r : records) append(r);
}

void Writer::flush_shard() {
    if (shard_.empty()) return;
    std::array<std::byte, checksum_bytes> checksum{};
    put(checksum.data(), crc32c(shard_));
    write_bytes(file_, shard_);
    write_bytes(file_, checksum);
    shard_.clear();
}

void Writer::finish() {
    if (!file_.is_open()) throw std::logic_error("writer is closed");
    flush_shard();
    file_.seekp(0);
    write_bytes(file_, make_header(vocab_, shard_size_, count_));
    file_.close();
}

Reader::Reader(const std::filesystem::path& path) {
    file_.exceptions(std::ios::badbit | std::ios::failbit);
    file_.open(path, std::ios::binary);
    Header header{};
    read_bytes(file_, header);
    vocab_ = get(header.data() + 20);
    shard_size_ = get(header.data() + 24);
    count_ = get<std::uint64_t>(header.data() + 32);
    // Regenerating the canonical header checks the CRC and all fixed fields.
    if (header != make_header(vocab_, shard_size_, count_))
        throw std::runtime_error("invalid archive header or CRC32C");
    check_layout(vocab_, shard_size_);
    file_.seekg(0, std::ios::end);
    if (file_.tellg() != offset(count_, shard_size_))
        throw std::runtime_error("archive length mismatch");
}

void Reader::load_shard(std::uint64_t number) {
    if (number == loaded_) return;
    loaded_ = UINT64_MAX;
    const auto first = number * shard_size_;
    const auto rows = std::min<std::uint64_t>(shard_size_, count_ - first);
    shard_.resize(static_cast<std::size_t>(rows) * record_bytes);
    file_.seekg(offset(first, shard_size_));
    read_bytes(file_, shard_);
    std::array<std::byte, checksum_bytes> checksum{};
    read_bytes(file_, checksum);
    if (crc32c(shard_) != get(checksum.data()))
        throw std::runtime_error("shard CRC32C mismatch");
    loaded_ = number;
}

Record Reader::at(std::uint64_t index) {
    Record result;
    read(index, std::span(&result, 1));
    return result;
}

void Reader::read(std::uint64_t first, std::span<Record> output) {
    if (first > count_ || output.size() > count_ - first)
        throw std::out_of_range("archive slice");
    while (!output.empty()) {
        load_shard(first / shard_size_);
        const auto local = static_cast<std::size_t>(first % shard_size_);
        const auto n = std::min(output.size(), shard_.size() / record_bytes - local);
        for (std::size_t i = 0; i < n; ++i)
            output[i] = unpack(shard_.data() + (local + i) * record_bytes, vocab_);
        output = output.subspan(n);
        first += n;
    }
}

std::vector<Record> Reader::slice(std::uint64_t first, std::size_t length) {
    if (first > count_ || length > count_ - first)
        throw std::out_of_range("archive slice");
    std::vector<Record> result(length);
    read(first, result);
    return result;
}

void Reader::verify_all() {
    loaded_ = UINT64_MAX;
    for (std::uint64_t i = 0; i < count_; i += shard_size_) {
        load_shard(i / shard_size_);
        for (std::size_t j = 0; j < shard_.size(); j += record_bytes)
            (void)unpack(shard_.data() + j, vocab_);
    }
}
} // namespace kld
