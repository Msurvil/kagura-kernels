#include "kvextend/codec.hpp"
#include "little_endian.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace kvextend {
namespace {

constexpr std::array<Byte, 4> magic{'K', 'V', 'D', '1'};
constexpr std::size_t header_bytes = 68;
constexpr std::size_t crc_bytes = 4;

std::uint32_t checked_count(std::size_t n) {
    if (n > std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("KVD1 count exceeds 32 bits");
    }
    return static_cast<std::uint32_t>(n);
}

// All counts on the wire are at most 32 bits. Widen before every product,
// including on targets with a 32-bit size_t.
std::uint64_t wire_size(Layout layout, std::uint32_t total, std::uint32_t reused,
                        std::uint32_t metadata, bool delta) {
    const std::uint64_t blocks = total / layout.block_tokens + (total % layout.block_tokens != 0);
    const std::uint64_t checkpoints = total / layout.block_tokens / layout.checkpoint_blocks;
    return header_bytes + (delta ? 32u : 0u) + 8 * blocks + 32 * checkpoints
           + 4ull * (total - reused) + metadata + crc_bytes;
}

class Writer {
public:
    explicit Writer(std::uint64_t size) {
        if (size > data.max_size()) {
            throw std::length_error("KVD1 frame too large");
        }
        data.reserve(static_cast<std::size_t>(size));
    }

    void put(std::span<const Byte> bytes) {
        data.insert(data.end(), bytes.begin(), bytes.end());
    }

    template<std::unsigned_integral T>
    void put(T value) {
        put(detail::little_endian(value));
    }

    std::vector<Byte> data;
};

class Reader {
public:
    explicit Reader(std::span<const Byte> bytes) : remaining_(bytes) {}

    std::span<const Byte> take(std::size_t n) {
        if (n > remaining_.size()) {
            throw std::invalid_argument("truncated KVD1 field");
        }
        const auto bytes = remaining_.first(n);
        remaining_ = remaining_.subspan(n);
        return bytes;
    }

    template<std::unsigned_integral T>
    T number() {
        const auto bytes = take(sizeof(T));
        T value = 0;
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            value |= static_cast<T>(bytes[i]) << (8 * i);
        }
        return value;
    }

    void expect(std::span<const Byte> expected) {
        const auto actual = take(expected.size());
        if (!std::equal(actual.begin(), actual.end(), expected.begin())) {
            throw std::invalid_argument("KVD1 signature or anchor mismatch");
        }
    }

private:
    std::span<const Byte> remaining_;
};

void check_base(const Checkpoint& base, std::uint64_t session, Layout layout) {
    if (base.session_id != session || base.prefix.layout() != layout) {
        throw std::invalid_argument("incompatible KVD1 base");
    }
}

} // namespace

std::vector<Byte> encode(const Checkpoint& current, const Checkpoint* base) {
    const auto& prefix = current.prefix;
    const auto layout = prefix.layout();
    const auto total = checked_count(prefix.tokens().size());
    const auto metadata = checked_count(current.metadata.size());
    std::uint32_t reused = 0;
    if (base) {
        check_base(*base, current.session_id, layout);
        reused = checked_count(base->prefix.match(prefix).reused_tokens);
    }

    Writer frame(wire_size(layout, total, reused, metadata, base != nullptr));
    frame.put(magic);
    frame.put(std::uint32_t{base != nullptr});
    frame.put(current.session_id);
    frame.put(layout.block_tokens);
    frame.put(layout.checkpoint_blocks);
    frame.put(total);
    frame.put(reused);
    frame.put(metadata);
    frame.put(prefix.digest());
    if (base) {
        frame.put(base->prefix.digest());
    }
    for (auto hash : prefix.block_hashes()) {
        frame.put(hash);
    }
    for (const auto& checkpoint : prefix.checkpoints()) {
        frame.put(checkpoint);
    }
    for (Token token : prefix.tokens().subspan(reused)) {
        frame.put(token);
    }
    frame.put(current.metadata);
    frame.put(crc32c(frame.data));
    return std::move(frame.data);
}

Decoded decode(std::span<const Byte> frame, const Checkpoint* base) {
    if (frame.size() < header_bytes + crc_bytes) {
        throw std::invalid_argument("truncated KVD1 header");
    }
    const auto body = frame.first(frame.size() - crc_bytes);
    if (crc32c(body) != Reader(frame.last(crc_bytes)).number<std::uint32_t>()) {
        throw std::invalid_argument("KVD1 CRC32C mismatch");
    }
    Reader reader(body);
    reader.expect(magic);
    const auto flags = reader.number<std::uint32_t>();
    if (flags != (base ? 1u : 0u)) {
        throw std::invalid_argument("unsupported KVD1 flags or missing/unexpected base");
    }
    const auto session = reader.number<std::uint64_t>();
    const Layout layout{reader.number<std::uint32_t>(), reader.number<std::uint32_t>()};
    const auto total = reader.number<std::uint32_t>();
    const auto reused = reader.number<std::uint32_t>();
    const auto metadata_size = reader.number<std::uint32_t>();
    const auto digest = reader.take(32);
    if (!layout.block_tokens || !layout.checkpoint_blocks || reused > total ||
        reused > (base ? base->prefix.tokens().size() : 0) ||
        wire_size(layout, total, reused, metadata_size, base != nullptr) != frame.size()) {
        throw std::invalid_argument("invalid KVD1 dimensions");
    }
    if (base) {
        check_base(*base, session, layout);
        reader.expect(base->prefix.digest());
    }

    const std::size_t blocks = total / layout.block_tokens + (total % layout.block_tokens != 0);
    const std::size_t checkpoints = total / layout.block_tokens / layout.checkpoint_blocks;
    Reader anchors(reader.take(blocks * 8 + checkpoints * 32));

    std::vector<Token> tokens;
    tokens.reserve(total);
    if (reused) {
        const auto retained = base->prefix.tokens().first(reused);
        tokens.insert(tokens.end(), retained.begin(), retained.end());
    }
    while (tokens.size() < total) {
        tokens.push_back(reader.number<Token>());
    }
    const auto metadata = reader.take(metadata_size);
    Prefix prefix(tokens, layout);
    if (base && base->prefix.match(prefix).reused_tokens != reused) {
        throw std::invalid_argument("noncanonical KVD1 reuse count");
    }
    if (!std::equal(digest.begin(), digest.end(), prefix.digest().begin())) {
        throw std::invalid_argument("KVD1 token digest mismatch");
    }
    for (auto hash : prefix.block_hashes()) {
        if (anchors.number<std::uint64_t>() != hash) {
            throw std::invalid_argument("KVD1 block hash mismatch");
        }
    }
    for (const auto& checkpoint : prefix.checkpoints()) {
        anchors.expect(checkpoint);
    }
    return {{session, std::move(prefix), {metadata.begin(), metadata.end()}}, reused};
}

} // namespace kvextend
