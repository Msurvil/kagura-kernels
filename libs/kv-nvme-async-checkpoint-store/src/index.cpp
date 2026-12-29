#include "index.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace kv::detail {
namespace {
using U32 = std::uint32_t;
using U64 = std::uint64_t;
constexpr auto max32 = std::numeric_limits<U32>::max();
constexpr U64 signature = 0x01314c4157564bULL;
constexpr std::size_t header_bytes = 32;
constexpr std::size_t block_bytes = 32, entry_bytes = 16;

U64 page_count(U64 length) { return length / page_size + (length % page_size != 0); }
U64 padded(U64 length) { return page_count(length) * page_size; }

struct IdHash {
    std::size_t operator()(const Fingerprint& id) const noexcept {
        return static_cast<std::size_t>(id.low);
    }
};

struct Writer {
    Bytes out;
    std::size_t pos{};
    template<typename T> void integer(T value) {
        for (std::size_t i = 0; i < sizeof(T); ++i) {
            out[pos++] = std::byte(value & 255);
            value >>= 8;
        }
    }
};

struct Reader {
    std::span<const std::byte> remaining;
    std::span<const std::byte> take(std::size_t length) {
        if (length > remaining.size()) throw Corruption("short WAL field");
        auto result = remaining.first(length);
        remaining = remaining.subspan(length);
        return result;
    }
    template<typename T> T integer() {
        auto field = take(sizeof(T));
        T value = 0;
        for (auto it = field.rbegin(); it != field.rend(); ++it)
            value = (value << 8) | std::to_integer<T>(*it);
        return value;
    }
};

U64 entry_cost(const Entry& item) {
    return entry_bytes + item.key.size() + 4ULL * item.slots.size();
}
} // namespace

Limits::Limits(U64 max_bytes) {
    // Up to two images in the active log and one in a replacement log.
    const auto total = max_bytes / page_size;
    if (total < 5 || total > max32)
        throw std::invalid_argument("budget must be between 5 sectors and 16 TiB exclusive");
    image_bytes = std::max<U64>(1, total / 48) * page_size;
    slots = total - 3 * (image_bytes / page_size);
}

Index::Iterator Index::find(const std::string& key) {
    return std::find_if(lru.begin(), lru.end(), [&](const Entry& e) { return e.key == key; });
}
Index::Iterator Index::require(const std::string& key) {
    auto it = find(key);
    if (it == lru.end()) throw std::out_of_range("checkpoint not found");
    return it;
}
void Index::remove(Iterator it) {
    for (auto slot : it->slots) {
        auto& page = blocks.at(slot);
        if (--page.references == 0) blocks.erase(slot);
    }
    lru.erase(it);
}

std::size_t Index::staging_pages() const {
    std::size_t count = 0;
    for (const auto& e : lru) count = std::max(count, e.distinct);
    return count;
}

U64 Index::extent() const {
    U64 length = 0;
    for (const auto& [slot, block] : blocks)
        length = std::max(length, (U64(slot) + 1) * page_size);
    return length;
}

U64 Index::frame_size() const {
    U64 total = header_bytes + blocks.size() * block_bytes;
    for (const auto& e : lru) total += entry_cost(e);
    return padded(total);
}

std::vector<Transfer> Index::insert(std::string key, Bytes& bytes, bool pinned, Limits limits) {
    const auto count = page_count(bytes.size());
    if (key.size() > max32 || count > max32 ||
        header_bytes + entry_bytes + key.size() + count * 4 > limits.image_bytes)
        throw BudgetExceeded("checkpoint metadata exceeds the WAL budget");

    Entry item{std::move(key), bytes.size(), pinned, {}, 0};
    item.slots.reserve(count);
    bytes.resize(count * page_size);
    std::vector<Transfer> writes;
    struct Hit { Slot slot; bool used; };
    std::unordered_map<Fingerprint, Hit, IdHash> by_id;
    by_id.reserve(blocks.size() + count);
    for (const auto& [slot, block] : blocks) by_id.emplace(block.id, Hit{slot, false});

    // Allocate against the *old* live set. No overwrite, even for an evicted page,
    // is safe until the WAL that removes its last reference has reached disk.
    Slot cursor = 0;
    for (std::size_t offset = 0; offset < bytes.size(); offset += page_size) {
        auto id = fingerprint(Sector(bytes.data() + offset, page_size));
        auto [it, fresh] = by_id.try_emplace(id, Hit{});
        auto& hit = it->second;
        if (fresh) {
            while (blocks.contains(cursor)) ++cursor;
            if (cursor >= limits.slots)
                throw BudgetExceeded("insufficient free slots for a crash-safe write");
            hit.slot = cursor++;
            blocks.emplace(hit.slot, Block{id, 0});
            writes.push_back({hit.slot, offset});
        }
        if (!hit.used) {
            hit.used = true;
            ++item.distinct;
        }
        ++blocks.at(hit.slot).references;
        item.slots.push_back(hit.slot);
    }

    if (auto previous = find(item.key); previous != lru.end()) remove(previous);
    lru.push_back(std::move(item));

    U64 metadata = header_bytes;
    for (const auto& e : lru) metadata += entry_cost(e);
    auto victim = lru.begin();
    auto staging = staging_pages();
    while (blocks.size() + staging > limits.slots ||
           metadata + blocks.size() * block_bytes > limits.image_bytes) {
        auto newest = std::prev(lru.end());
        while (victim != newest && victim->pinned) ++victim;
        if (victim == newest) throw BudgetExceeded("checkpoint and pinned entries exceed budget");
        const auto largest = victim->distinct == staging;
        metadata -= entry_cost(*victim);
        remove(victim++);
        if (largest) staging = staging_pages();
    }
    return writes;
}

// Each WAL commit is a complete after-image. The independent header CRC
// protects the length used to skip superseded images during warm recovery.
Bytes Index::encode() const {
    Writer writer{Bytes(frame_size())};
    writer.integer(signature);
    writer.integer(static_cast<U64>(writer.out.size()));
    writer.integer(static_cast<U32>(blocks.size()));
    writer.integer(static_cast<U32>(lru.size()));
    writer.integer(crc32c(std::span(writer.out).first(writer.pos)));
    writer.pos = header_bytes; // leave space for the frame CRC
    for (const auto& [slot, block] : blocks) {
        writer.integer(slot);
        writer.integer(block.id.crc);
        writer.integer(block.id.low);
        writer.integer(block.id.high);
        writer.integer(block.references);
    }
    for (const auto& item : lru) {
        writer.integer(static_cast<U32>(item.key.size()));
        writer.integer(static_cast<U32>(item.pinned));
        writer.integer(item.bytes);
        std::memcpy(writer.out.data() + writer.pos, item.key.data(), item.key.size());
        writer.pos += item.key.size();
        for (auto slot : item.slots) writer.integer(slot);
    }
    writer.pos = header_bytes - 4;
    writer.integer(crc32c(writer.out)); // frame CRC field is zero during calculation
    return std::move(writer.out);
}

Index Index::decode(std::span<const std::byte> frame) {
    Reader reader{frame};
    if (reader.integer<U64>() != signature) throw Corruption("unknown WAL version");
    if (reader.integer<U64>() != frame.size()) throw Corruption("invalid WAL length");
    Index index;
    const auto page_total = reader.integer<U32>();
    const auto checkpoint_total = reader.integer<U32>();
    reader.take(8); // verified CRCs
    if (U64(page_total) * block_bytes + U64(checkpoint_total) * entry_bytes > reader.remaining.size())
        throw Corruption("invalid WAL counts");

    std::unordered_map<Slot, U64> refs;
    std::unordered_set<Fingerprint, IdHash> ids;
    refs.reserve(page_total);
    ids.reserve(page_total);
    index.blocks.reserve(page_total);
    for (U32 i = 0; i < page_total; ++i) {
        const auto slot = reader.integer<U32>();
        const auto crc = reader.integer<U32>();
        Fingerprint id{reader.integer<U64>(), reader.integer<U64>(), crc};
        const auto count = reader.integer<U64>();
        if (!count || !ids.insert(id).second || !refs.emplace(slot, count).second)
            throw Corruption("invalid block dictionary");
        index.blocks.emplace(slot, Block{id, 0});
    }

    std::unordered_set<std::string> keys;
    for (U32 i = 0; i < checkpoint_total; ++i) {
        auto length = reader.integer<U32>();
        auto pin = reader.integer<U32>();
        auto bytes = reader.integer<U64>();
        auto key = reader.take(length);
        const auto count = page_count(bytes);
        if (pin > 1 || count > max32 || count > reader.remaining.size() / 4)
            throw Corruption("invalid checkpoint descriptor");
        Entry item{{reinterpret_cast<const char*>(key.data()), length}, bytes, pin != 0, {}, 0};
        if (!keys.insert(item.key).second) throw Corruption("duplicate key");
        item.slots.reserve(count);
        std::unordered_set<Slot> distinct;
        for (U64 j = 0; j < count; ++j) {
            auto slot = reader.integer<Slot>();
            auto it = index.blocks.find(slot);
            if (it == index.blocks.end()) throw Corruption("invalid page reference");
            ++it->second.references;
            item.slots.push_back(slot);
            distinct.insert(slot);
        }
        item.distinct = distinct.size();
        index.lru.push_back(std::move(item));
    }
    for (const auto& [slot, block] : index.blocks)
        if (block.references != refs.at(slot)) throw Corruption("refcount mismatch");
    if (index.frame_size() != frame.size()) throw Corruption("invalid frame size");
    return index;
}

Recovered recover(Files& files, Limits limits) {
    Recovered state;
    const auto wal_size = files.wal_size();
    const auto data_size = files.data_size();
    struct Candidate { U64 offset, size; U32 crc; };
    std::vector<Candidate> candidates;
    // Follow only CRC-protected boundaries from byte zero. An opaque binary
    // key may itself contain a complete, sector-aligned copy of a WAL frame.
    for (U64 offset = 0; wal_size - offset >= page_size;) {
        std::array<std::byte, header_bytes> header{};
        files.read_wal(offset, header);
        Reader reader{header};
        const auto magic = reader.integer<U64>();
        const auto size = reader.integer<U64>();
        reader.take(8);
        if (reader.integer<U32>() != crc32c(std::span(header).first(24))) break;
        if (magic != signature) throw Corruption("unknown WAL version");
        if (size == 0 || size % page_size || size > wal_size - offset) break;
        if (size > limits.image_bytes || offset + size > 2 * limits.image_bytes)
            throw BudgetExceeded("WAL exceeds configured budget");
        candidates.push_back({offset, size, reader.integer<U32>()});
        offset += size;
    }
    while (!candidates.empty()) {
        const auto candidate = candidates.back();
        Bytes frame(candidate.size);
        files.read_wal(candidate.offset, frame);
        std::fill_n(frame.begin() + header_bytes - 4, 4, std::byte{});
        if (candidate.crc != crc32c(frame)) {
            candidates.pop_back();
            continue;
        }
        state.index = Index::decode(frame);
        state.valid_bytes = candidate.offset + candidate.size;
        state.records = candidates.size();
        break;
    }
    auto& index = state.index;
    const auto extent = index.extent();
    if (extent > data_size) throw Corruption("committed block missing");
    if (extent > limits.slots * page_size || index.blocks.size() + index.staging_pages() > limits.slots ||
        index.frame_size() > limits.image_bytes || state.valid_bytes > 2 * limits.image_bytes)
        throw BudgetExceeded("existing store exceeds configured budget");
    files.seal_wal(state.valid_bytes);
    if (extent < data_size) files.trim_data(extent);
    return state;
}
} // namespace kv::detail
