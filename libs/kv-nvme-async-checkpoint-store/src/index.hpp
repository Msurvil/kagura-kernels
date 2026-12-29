#pragma once

#include "io.hpp"

#include <list>
#include <unordered_map>

namespace kv::detail {
using Slot = std::uint32_t;

struct Limits {
    explicit Limits(std::uint64_t max_bytes);
    std::uint64_t image_bytes;
    std::uint64_t slots;
};

struct Block {
    Fingerprint id;
    std::uint64_t references;
};

struct Entry {
    std::string key;
    std::uint64_t bytes;
    bool pinned;
    std::vector<Slot> slots;
    std::size_t distinct;
};

struct Index {
    std::unordered_map<Slot, Block> blocks;
    std::list<Entry> lru; // oldest first

    using Iterator = std::list<Entry>::iterator;
    Iterator find(const std::string& key);
    Iterator require(const std::string& key);
    void remove(Iterator it);
    std::vector<Transfer> insert(std::string key, Bytes& bytes, bool pinned, Limits limits);
    std::size_t staging_pages() const;
    std::uint64_t extent() const;
    std::uint64_t frame_size() const;
    Bytes encode() const;
    static Index decode(std::span<const std::byte> frame);
};

// Bound the number of small header reads even on a multi-terabyte budget.
inline constexpr std::size_t max_wal_records = 256;

struct Recovered {
    Index index;
    std::uint64_t valid_bytes{};
    std::size_t records{};
};
Recovered recover(Files& files, Limits limits);

} // namespace kv::detail
