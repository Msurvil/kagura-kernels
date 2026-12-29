#pragma once

#include "kvwal/format.hpp"
#include "kvwal/storage.hpp"

namespace kvwal {

struct Options {
    std::uint32_t page_bytes = 16 * 1024;
    std::uint32_t max_links = 65536;
    std::uint64_t disk_bytes = 1ULL << 30;

    // Includes the slab header and two worst-case WAL images.
    [[nodiscard]] std::uint64_t bytes_for(std::uint32_t pages) const noexcept;
};

struct Stats {
    std::uint32_t capacity;
    std::uint32_t resident;
    std::uint32_t unreferenced;
    std::uint32_t sessions;
    std::uint32_t links;
    std::uint64_t wal_bytes;
    std::uint64_t wal_limit;
    std::uint64_t last_lsn;
};

// Single writer. The storage must outlive the store. Construction runs recover().
class Store {
public:
    explicit Store(Storage& storage, Options options = {});
    ~Store();
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;

    // Replace all links for this session atomically. Empty input deletes it.
    // Returns false if the new checkpoint cannot fit alongside pinned pages.
    [[nodiscard]] bool checkpoint(std::uint64_t session, std::span<const std::byte> pages);
    [[nodiscard]] bool erase(std::uint64_t session);
    [[nodiscard]] bool read(std::uint64_t session, std::uint32_t ordinal,
                            std::span<std::byte> page);
    [[nodiscard]] std::uint32_t page_count(std::uint64_t session) const;
    [[nodiscard]] std::uint32_t references(std::uint64_t session, std::uint32_t ordinal) const;
    [[nodiscard]] Stats stats() const;
    void recover();
    void compact();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace kvwal
