#include "kvwal/store.hpp"
#include "kvwal/hash.hpp"
#include "binary.hpp"
#include "index.hpp"

#include <array>
#include <cstring>
#include <stdexcept>

namespace kvwal {
namespace {

using detail::Id;
using detail::Key;
using detail::none;

// A snapshot uses <= P + 2L + 1 frames. An append can then evict P
// slots, allocate P slots, publish L links and commit once.
constexpr Key log_limit(Key pages, Key links) noexcept {
    return frame_size * (3 * (pages + links) + 2);
}

Id capacity(const Options& options) {
    if (options.page_bytes < alignment || options.page_bytes > 256 * 1024 ||
        options.page_bytes % alignment || !options.max_links || options.max_links == none ||
        options.disk_bytes < options.bytes_for(1))
        throw std::invalid_argument("invalid page size, link limit or disk budget");
    if (options.bytes_for(none) <= options.disk_bytes)
        throw std::invalid_argument("too many page slots");
    // WAL reservations grow in whole filesystem blocks.
    Id low = 1, high = none;
    while (high - low > 1) {
        const Id mid = low + (high - low) / 2;
        if (options.bytes_for(mid) <= options.disk_bytes) low = mid;
        else high = mid;
    }
    return low;
}

using Header = std::array<std::byte, alignment>;

Header slab_header(const Options& options) {
    Header bytes{};
    auto* p = bytes.data();
    std::memcpy(p, "KVS2", 4);
    detail::put(p + 4, options.page_bytes);
    detail::put(p + 8, options.max_links);
    detail::put(p + 12, options.disk_bytes);
    detail::put(p + 20, crc32c(std::span{bytes}.first<20>()));
    return bytes;
}

using LogBuffer = std::array<std::byte, 1024 * frame_size>;

struct Writer {
    Storage& io;
    LogBuffer& buffer;
    File file;
    Key offset;
    Key lsn;
    std::size_t used = 0;

    void flush() {
        if (!used) return;
        io.write(file, offset, std::span{buffer}.first(used));
        offset += used;
        used = 0;
    }

    void push(Op op, Key value, Id index) {
        if (lsn == std::numeric_limits<Key>::max()) throw std::overflow_error("LSN exhausted");
        auto bytes = encode({op, ++lsn, value, index});
        std::memcpy(buffer.data() + used, bytes.data(), frame_size);
        used += frame_size;
        if (used == buffer.size()) flush();
    }

    void sync() {
        flush();
        io.sync(file);
    }
};

struct Allocation {
    Key hash;
    Id slot;
    Id source;
    Id next;
};

} // namespace

std::uint64_t Options::bytes_for(std::uint32_t pages) const noexcept {
    const Key blocks = (log_limit(pages, max_links) + alignment - 1) / alignment;
    const Key overhead = alignment * (1 + 2 * blocks);
    constexpr Key max = std::numeric_limits<Key>::max();
    if (pages && page_bytes > (max - overhead) / pages) return max;
    return overhead + Key{pages} * page_bytes;
}

struct Store::Impl {
    Storage& io;
    const Options options;
    const Id slots;
    const Key limit;
    detail::Index index;
    LogBuffer buffer{};
    std::vector<std::byte> scratch;
    std::vector<Id> selected, origins, pending_heads;
    std::vector<Allocation> fresh;
    Id allocated = 0;
    Key end = 0, lsn = 0;
    bool ready = false;

    Impl(Storage& storage, Options config)
        : io(storage), options(config), slots(capacity(config)),
          limit(log_limit(slots, options.max_links)), index(slots, options.max_links),
          scratch(options.page_bytes), selected(options.max_links), origins(options.max_links),
          pending_heads(slots, none), fresh(slots) {}

    void require_ready() const {
        if (!ready) throw std::logic_error("store needs recovery");
    }

    [[nodiscard]] Key offset(Id slot) const noexcept {
        return alignment + Key{slot} * options.page_bytes;
    }

    [[nodiscard]] bool fits(Key session, Id count) const noexcept {
        return count <= options.max_links - (index.link_count - index.count(session));
    }

    void verify_header() {
        const auto size = io.size(File::slab);
        const Header expected = slab_header(options);
        if (size < alignment && !io.size(File::wal)) {
            io.write(File::slab, 0, expected);
            io.sync(File::slab);
            return;
        }
        if (size < alignment || size > offset(slots))
            throw std::runtime_error("invalid slab length");
        Header actual{};
        io.read(File::slab, 0, actual);
        if (actual != expected) throw std::runtime_error("bad slab header or mismatched options");
    }

    // Keep zero-reference pages in LRU order. A metadata-only transaction
    // populates the empty catalog before replaying the session link lists.
    void snapshot() {
        io.resize(File::staging, 0);
        Writer out{io, buffer, File::staging, 0, lsn};
        for (Id i = index.oldest; i != none; i = index.pages[i].newer)
            out.push(Op::AllocPage, index.pages[i].hash, i);
        for (Id i = 0; i < slots; ++i)
            if (index.pages[i].refs) out.push(Op::AllocPage, index.pages[i].hash, i);
        out.push(Op::CommitCheckpoint, 0, 0);
        for (const auto& session : index.sessions) {
            if (!session.count) continue;
            for (Id i = session.first; i != none; i = index.links[i].next)
                out.push(Op::LinkPrefix, session.key, index.links[i].page);
            out.push(Op::CommitCheckpoint, session.key, session.count);
        }
        out.sync();
        io.replace_wal();
        end = out.offset;
        lsn = out.lsn;
    }

    void publish(Key session, Id count) noexcept {
        for (Id i = 0; i < allocated; ++i)
            index.insert(fresh[i].slot, fresh[i].hash);
        index.replace(session, std::span{selected}.first(count));
        allocated = 0;
    }

    // A valid eviction is a standalone durability boundary. Other changes
    // remain staged until their count and session match a complete commit.
    bool replay(Frame f, Id& count, Key& session) {
        const Id slot = f.index;
        if (f.op != Op::CommitCheckpoint && slot >= slots) return false;
        switch (f.op) {
        case Op::AllocPage:
            if (count || !index.vacant(slot) || index.pages[slot].marked) return false;
            index.pages[slot].marked = true;
            fresh[allocated++] = {f.value, slot, 0, none};
            break;
        case Op::LinkPrefix:
            if (count == options.max_links || (count && session != f.value) ||
                (index.vacant(slot) && !index.pages[slot].marked)) return false;
            session = f.value;
            selected[count++] = slot;
            break;
        case Op::CommitCheckpoint:
            if (count != f.index || (count && session != f.value) || !fits(f.value, count))
                return false;
            publish(f.value, count);
            count = 0;
            break;
        case Op::EvictPage:
            if (allocated || count || index.vacant(slot) || index.pages[slot].refs ||
                index.pages[slot].hash != f.value) return false;
            index.evict(slot);
            break;
        }
        return true;
    }

    void scan_log() {
        const Key size = io.size(File::wal);
        const Key complete = std::min(size - size % frame_size, limit);
        Key previous = 0, session = 0;
        Id count = 0;
        end = lsn = 0;
        bool valid = true;
        for (Key pos = 0; valid && pos < complete;) {
            auto bytes = std::span{buffer}.first(static_cast<std::size_t>(
                std::min<Key>(buffer.size(), complete - pos)));
            io.read(File::wal, pos, bytes);
            while (!bytes.empty()) {
                Frame f{};
                if (!decode(bytes.first<frame_size>(), f) ||
                    (previous && f.lsn != previous + 1) || !replay(f, count, session)) {
                    valid = false;
                    break;
                }
                previous = f.lsn;
                pos += frame_size;
                if (f.op == Op::CommitCheckpoint || f.op == Op::EvictPage) {
                    lsn = f.lsn;
                    end = pos;
                }
                bytes = bytes.subspan(frame_size);
            }
        }
        for (Id i = 0; i < allocated; ++i) index.pages[fresh[i].slot].marked = false;
        allocated = 0;
        if (end != size) io.resize(File::wal, end);
        // A prior writer might have exited between write and sync. Persist
        // recovered evictions before any subsequent reuse of those slots.
        io.sync(File::wal);
    }

    void recover() {
        ready = false;
        verify_header();
        io.resize(File::staging, 0);
        index.reset();
        allocated = 0;
        std::fill(pending_heads.begin(), pending_heads.end(), none);
        scan_log();

        // Validate only the final occupants. Replaying old allocations
        // against overwritten slots would invalidate legitimate history.
        const Key size = io.size(File::slab);
        bool damaged = false;
        for (Id i = 0; i < slots; ++i) {
            if (index.vacant(i)) continue;
            if (offset(i + 1) <= size) {
                io.read(File::slab, offset(i), scratch);
                if (hash64(scratch) == index.pages[i].hash) continue;
            }
            damaged = index.pages[i].marked = true;
        }
        if (damaged) {
            index.discard_marked();
            snapshot();
        }
        ready = true;
    }

    using Input = std::span<const std::byte>;

    Input block(Input input, Id i) const noexcept {
        return input.subspan(std::size_t{i} * options.page_bytes, options.page_bytes);
    }

    Id match(Key hash, Input page) {
        for (Id i = index.lookup(hash); i != none; i = index.pages[i].chain) {
            if (index.pages[i].hash != hash) continue;
            io.read(File::slab, offset(i), scratch);
            if (!std::memcmp(scratch.data(), page.data(), page.size())) return i;
        }
        return none;
    }

    Id stage(Input input, Id source, Key hash) noexcept {
        auto& head = pending_heads[hash % slots];
        for (Id j = head; j != none; j = fresh[j].next) {
            if (fresh[j].hash == hash &&
                !std::memcmp(block(input, source).data(), block(input, fresh[j].source).data(),
                             options.page_bytes)) return j;
        }
        if (allocated == slots) return none;
        const Id j = allocated++;
        fresh[j] = {hash, none, source, head};
        head = j;
        return j;
    }

    // Pin every existing match before choosing any victims: a later input
    // block may reuse the oldest idle slot. Rejection leaves the index intact.
    bool plan(Input input, Id count) {
        Id scanned = 0;
        for (; scanned < count; ++scanned) {
            const auto page = block(input, scanned);
            const Key hash = hash64(page);
            const Id slot = selected[scanned] = match(hash, page);
            if (slot != none) index.pages[slot].marked = true;
            else if ((origins[scanned] = stage(input, scanned, hash)) == none) break;
        }
        Id chosen = 0;
        Id victim = index.oldest;
        Id vacant = index.next_free(0);
        for (; chosen < allocated; ++chosen) {
            if (vacant != none) {
                fresh[chosen].slot = vacant;
                vacant = index.next_free(vacant + 1);
            } else {
                while (victim != none && index.pages[victim].marked)
                    victim = index.pages[victim].newer;
                if (victim == none) break;
                fresh[chosen].slot = victim;
                victim = index.pages[victim].newer;
            }
        }
        for (Id i = 0; i < allocated; ++i) pending_heads[fresh[i].hash % slots] = none;
        for (Id i = 0; i < scanned; ++i) {
            if (selected[i] != none) index.pages[selected[i]].marked = false;
            else selected[i] = fresh[origins[i]].slot;
        }
        if (scanned == count && chosen == allocated) return true;
        allocated = 0;
        return false;
    }

    bool checkpoint(Key session, Input input) {
        require_ready();
        if (input.size() % options.page_bytes) throw std::invalid_argument("partial input page");
        const auto length = input.size() / options.page_bytes;
        if (length > options.max_links || !fits(session, static_cast<Id>(length))) return false;
        if (!length && !index.count(session)) return true;

        const Id count = static_cast<Id>(length);
        ready = false;
        if (!plan(input, count)) {
            ready = true;
            return false;
        }
        const Key needed = (2 * Key{allocated} + count + 1) * frame_size;
        if (end + needed > limit) snapshot();
        Writer out{io, buffer, File::wal, end, lsn};
        for (Id i = 0; i < allocated; ++i) {
            const Id slot = fresh[i].slot;
            if (!index.vacant(slot)) {
                out.push(Op::EvictPage, index.pages[slot].hash, slot);
                index.evict(slot);
            }
        }
        if (allocated) {
            // Both invalidations and new allocation intents must be durable
            // before touching a slot. Links stay private until the commit.
            for (Id i = 0; i < allocated; ++i)
                out.push(Op::AllocPage, fresh[i].hash, fresh[i].slot);
            out.sync();
            for (Id i = 0; i < allocated; ++i)
                io.write(File::slab, offset(fresh[i].slot), block(input, fresh[i].source));
            io.sync(File::slab);
        }
        for (Id i = 0; i < count; ++i) out.push(Op::LinkPrefix, session, selected[i]);
        out.push(Op::CommitCheckpoint, session, count);
        out.sync();
        end = out.offset;
        lsn = out.lsn;
        publish(session, count);
        ready = true;
        return true;
    }
};

Store::Store(Storage& storage, Options options)
    : impl_(std::make_unique<Impl>(storage, options)) {
    recover();
}

Store::~Store() = default;

bool Store::checkpoint(std::uint64_t session, std::span<const std::byte> pages) {
    return impl_->checkpoint(session, pages);
}

bool Store::erase(std::uint64_t session) {
    return page_count(session) && checkpoint(session, {});
}

bool Store::read(std::uint64_t session, std::uint32_t ordinal, std::span<std::byte> page) {
    impl_->require_ready();
    if (page.size() != impl_->options.page_bytes) throw std::invalid_argument("wrong output size");
    const Id slot = impl_->index.at(session, ordinal);
    if (slot == none) return false;
    impl_->io.read(File::slab, impl_->offset(slot), page);
    if (hash64(page) != impl_->index.pages[slot].hash)
        throw std::runtime_error("page verification failed");
    return true;
}

std::uint32_t Store::page_count(std::uint64_t session) const {
    impl_->require_ready();
    return impl_->index.count(session);
}

std::uint32_t Store::references(std::uint64_t session, std::uint32_t ordinal) const {
    impl_->require_ready();
    const Id slot = impl_->index.at(session, ordinal);
    return slot == none ? 0 : impl_->index.pages[slot].refs;
}

Stats Store::stats() const {
    impl_->require_ready();
    const auto& idx = impl_->index;
    return {impl_->slots, idx.resident, idx.idle, idx.session_count, idx.link_count,
            impl_->end, impl_->limit, impl_->lsn};
}

void Store::recover() { impl_->recover(); }

void Store::compact() {
    impl_->require_ready();
    impl_->ready = false;
    impl_->snapshot();
    impl_->ready = true;
}

} // namespace kvwal
