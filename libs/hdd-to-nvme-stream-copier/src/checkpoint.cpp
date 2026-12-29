#include "checkpoint.hpp"
#include "pipeline.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <stdexcept>

namespace streamcopy::detail {
namespace {
using Header = std::array<std::byte, 64>;

// Explicit big-endian fields avoid native struct padding and byte order.
Header header(Identity source, std::uint64_t interval, std::uint64_t offset) {
    constexpr auto magic = std::bit_cast<std::array<std::byte, 8>>(
        std::array{'H', 'D', 'D', 'C', 'K', 'P', '0', '1'});
    const std::uint64_t fields[] = {
        source.size, source.volume, source.index, source.modified, source.changed, interval, offset};
    Header result{};
    std::copy(magic.begin(), magic.end(), result.begin());
    std::size_t i = magic.size();
    for (auto field : fields) {
        for (int shift = 56; shift >= 0; shift -= 8)
            result[i++] = std::byte(field >> shift);
    }
    return result;
}

std::uint64_t record_bytes(std::uint64_t offset, std::uint64_t interval) {
    const auto records = offset / interval + (offset % interval != 0);
    if (records > (UINT64_MAX - sizeof(Header) - sizeof(Digest)) / sizeof(Digest))
        throw std::length_error("manifest too large");
    return records * sizeof(Digest);
}

void check_footer(File& file, const Sha256& checksum) {
    Digest stored{};
    read_fully(file, stored);
    if (stored != checksum.digest()) throw std::runtime_error("damaged checkpoint checksum");
}

// Reissue the old records in bounded chunks, including when the manifest
// exceeds the size of the copy pool. Verify the prior commit before replacing it.
void carry_forward(File& old, File& next, const Header& expected, std::uint64_t bytes,
                   Sha256& checksum) {
    Header previous{};
    read_fully(old, previous);
    if (previous != expected || old.identity().size != previous.size() + bytes + sizeof(Digest))
        throw std::runtime_error("checkpoint changed during transfer");
    Sha256 prior;
    prior.update(previous);
    std::array<std::byte, 16384> buffer;
    while (bytes) {
        auto chunk = std::span(buffer).first(static_cast<std::size_t>(
            std::min<std::uint64_t>(buffer.size(), bytes)));
        read_fully(old, chunk);
        prior.update(chunk);
        write_fully(next, chunk);
        checksum.update(chunk);
        bytes -= chunk.size();
    }
    check_footer(old, prior);
}
} // namespace

Paths::Paths(const fs::path& destination)
    : directory(destination.parent_path()), part(destination), manifest(destination) {
    if (directory.empty()) directory = ".";
    part += ".copy.part";
    manifest += ".copy.ckpt";
    temporary = manifest;
    temporary += ".tmp";
}

void hash_bytes(File& file, Sha256& hash, std::uint64_t length, std::span<std::byte> scratch) {
    while (length) {
        const auto n = static_cast<std::size_t>(std::min<std::uint64_t>(length, scratch.size()));
        auto chunk = scratch.first(n);
        read_fully(file, chunk);
        hash.update(chunk);
        length -= n;
    }
}

Sha256 Checkpoints::restore(File& data, std::span<std::byte> scratch, bool installed) {
    File file(paths_.manifest, Mode::read);
    Header stored{};
    read_fully(file, stored);
    std::uint64_t offset = 0;
    for (auto value : std::span(stored).last<8>()) offset = (offset << 8) | std::uint64_t(value);
    if (stored != header(source_, interval_, offset) || offset > source_.size ||
        (offset != source_.size && offset % interval_ != 0) ||
        file.identity().size != stored.size() + record_bytes(offset, interval_) + sizeof(Digest)) {
        throw std::runtime_error("invalid checkpoint or changed source/interval");
    }
    const auto size = data.identity().size;
    if (size < offset || (installed && (offset != source_.size || size != offset)))
        throw std::runtime_error("missing or truncated staged data");

    Sha256 checksum, prefix;
    checksum.update(stored);
    while (prefix.size() < offset) {
        Digest expected{};
        read_fully(file, expected);
        checksum.update(expected);
        hash_bytes(data, prefix, std::min(interval_, offset - prefix.size()), scratch);
        if (prefix.digest() != expected)
            throw std::runtime_error("saved destination prefix SHA-256 mismatch");
    }
    check_footer(file, checksum);
    offset_ = offset;
    return prefix;
}

void Checkpoints::save(std::uint64_t next, const Digest& prefix) {
    File file(paths_.temporary, Mode::create);
    const auto bytes = header(source_, interval_, next);
    Sha256 checksum;
    write_fully(file, bytes);
    checksum.update(bytes);
    if (next != 0) {
        File previous(paths_.manifest, Mode::read);
        carry_forward(previous, file, header(source_, interval_, offset_),
                      record_bytes(offset_, interval_), checksum);
        write_fully(file, prefix);
        checksum.update(prefix);
    }
    write_fully(file, checksum.digest());
    file.sync();
    file.close();
    replace(paths_.temporary, paths_.manifest, paths_.directory);
    offset_ = next;
}

} // namespace streamcopy::detail
