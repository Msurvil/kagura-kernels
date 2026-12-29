// SPDX-License-Identifier: MIT
#include <prompt_cache/disk_cache.hpp>

#include "storage.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <list>
#include <optional>
#include <system_error>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace prompt_cache {
namespace {

namespace fs = std::filesystem;
using storage::Id;
using Stamp = fs::file_time_type;
using Order = std::list<Id>;

struct Hash {
    std::size_t operator()(Key128 key) const noexcept {
        return std::hash<std::uint64_t>{}(key.lo ^ std::rotl(key.hi, 23));
    }
    std::size_t operator()(Id id) const noexcept {
        return (*this)(id.key) ^ std::hash<std::uint64_t>{}(std::rotl(id.model, 41));
    }
};

struct Entry {
    std::uint64_t bytes;
    // Pinned entries live outside the list, so victim selection is O(1).
    std::optional<Order::iterator> position;

    bool pinned() const { return !position; }
};

struct Index {
    Order order; // newest first
    std::unordered_map<Id, Entry, Hash> entries;
    std::unordered_map<Key128, std::size_t, Hash> model_counts;
    std::uint64_t used = 0;
    std::uint64_t pinned_bytes = 0;
    Stamp latest = Stamp::min();

    Stamp next_stamp() const {
        if (latest == Stamp::max()) {
            return latest;
        }
        return std::max(Stamp::clock::now(), latest + Stamp::duration{1});
    }

    ErrorCode absent(Key128 key) const {
        return model_counts.contains(key) ? ErrorCode::model_mismatch : ErrorCode::miss;
    }

    Entry* find(Id id) {
        auto it = entries.find(id);
        return it == entries.end() ? nullptr : &it->second;
    }

    void promote(Entry& entry) {
        if (entry.position) {
            order.splice(order.begin(), order, *entry.position);
        }
    }

    Entry& add(Id id, std::uint64_t bytes, bool pinned) {
        auto [it, inserted] = entries.emplace(id, Entry{bytes, std::nullopt});
        if (!inserted) {
            return it->second;
        }
        try {
            if (!pinned) {
                it->second.position = order.insert(order.begin(), id);
            }
            ++model_counts[id.key];
        } catch (...) {
            if (it->second.position) {
                order.erase(*it->second.position);
            }
            entries.erase(it);
            throw;
        }
        used += bytes;
        if (pinned) {
            pinned_bytes += bytes;
        }
        return it->second;
    }

    void erase(Id id) {
        auto it = entries.find(id);
        auto& entry = it->second;
        used -= entry.bytes;
        if (entry.position) {
            order.erase(*entry.position);
        } else {
            pinned_bytes -= entry.bytes;
        }
        auto count = model_counts.find(id.key);
        if (--count->second == 0) {
            model_counts.erase(count);
        }
        entries.erase(it);
    }
};

struct Recovered {
    Id id;
    std::uint64_t bytes;
    Stamp stamp;

    bool operator<(const Recovered& rhs) const {
        return std::tie(stamp, id.model, id.key.hi, id.key.lo) <
               std::tie(rhs.stamp, rhs.id.model, rhs.id.key.hi, rhs.id.key.lo);
    }
};

} // namespace

struct DiskCache::Impl {
    fs::path directory;
    std::uint64_t model;
    std::uint64_t limit;
    Index index;

    fs::path path(Id id) const { return directory / storage::filename(id); }

    bool touch(Id id) {
        std::error_code ec;
        const auto stamp = index.next_stamp();
        fs::last_write_time(path(id), stamp, ec);
        if (ec) {
            return false;
        }
        index.latest = stamp;
        return true;
    }

    // Commit directory changes together, including any victim removals.
    ErrorCode trim(bool dirty) {
        ErrorCode result = ErrorCode::ok;
        while (index.used > limit) {
            if (index.order.empty()) {
                result = ErrorCode::no_space;
                break;
            }
            const auto victim = index.order.back();
            std::error_code ec;
            fs::remove(path(victim), ec);
            if (ec) {
                result = ErrorCode::io_error;
                break;
            }
            index.erase(victim);
            dirty = true;
        }
        if (dirty && !storage::sync_directory(directory)) {
            return ErrorCode::io_error;
        }
        return result;
    }

    ErrorCode recover() {
        // Persist the directory entries created for a new cache as well as
        // the files later committed inside it.
        auto existing = directory;
        while (existing.has_relative_path() && !fs::exists(existing)) {
            existing = existing.parent_path();
        }
        if (fs::create_directories(directory)) {
            for (auto p = directory; p != existing;) {
                p = p.parent_path();
                if (!storage::sync_directory(p)) {
                    return ErrorCode::io_error;
                }
            }
        }
        std::vector<Recovered> files;
        bool dirty = false;
        for (const auto& file : fs::directory_iterator(directory)) {
            Id id{};
            const auto kind = storage::parse_name(file.path().filename(), id);
            if (kind == storage::Kind::other || !fs::is_regular_file(file.symlink_status())) {
                continue;
            }
            if (kind == storage::Kind::entry) {
                std::uint64_t bytes = 0;
                const auto result = storage::read(file.path(), id, bytes, nullptr);
                if (result == ErrorCode::ok) {
                    files.push_back({id, bytes, file.last_write_time()});
                    continue;
                }
                if (result != ErrorCode::corrupt && result != ErrorCode::model_mismatch) {
                    return result;
                }
            }
            // Remove only recognized temp files or proven invalid frames.
            fs::remove(file.path());
            dirty = true;
        }

        std::sort(files.begin(), files.end());
        Index rebuilt;
        rebuilt.entries.reserve(files.size());
        rebuilt.model_counts.reserve(files.size());
        for (const auto& file : files) {
            if (file.bytes > std::numeric_limits<std::uint64_t>::max() - rebuilt.used) {
                return ErrorCode::too_large;
            }
            const auto* old = index.find(file.id);
            rebuilt.add(file.id, file.bytes, old && old->pinned());
            rebuilt.latest = file.stamp;
        }
        index = std::move(rebuilt);
        return trim(dirty);
    }
};

DiskCache::DiskCache(fs::path directory, std::uint64_t model_hash, std::uint64_t max_disk_bytes)
    : impl_(std::make_unique<Impl>(Impl{fs::absolute(directory), model_hash, max_disk_bytes, {}})) {
    if (impl_->recover() != ErrorCode::ok) {
        throw std::system_error(std::make_error_code(std::errc::io_error), "cache recovery");
    }
}

DiskCache::~DiskCache() = default;

ErrorCode DiskCache::put(Key128 key, std::span<const std::byte> payload) {
    auto& cache = *impl_;
    auto& index = cache.index;
    if (cache.limit < header_bytes || payload.size() > cache.limit - header_bytes) {
        return ErrorCode::too_large;
    }
    const Id id{key, cache.model};
    const auto bytes = header_bytes + payload.size();
    auto* old = index.find(id);
    const auto old_bytes = old ? old->bytes : 0;
    const auto pinned = old && old->pinned();
    if (index.pinned_bytes - (pinned ? old_bytes : 0) > cache.limit - bytes) {
        return ErrorCode::no_space;
    }
    if (index.used - old_bytes > std::numeric_limits<std::uint64_t>::max() - bytes) {
        return ErrorCode::too_large;
    }

    const auto stamp = index.next_stamp();
    const auto path = cache.path(id);
    // Reserve all index nodes before publishing a new file. No allocation
    // is needed to update the entry after a successful rename.
    auto temp = path;
    temp += ".tmp";
    auto& entry = old ? *old : index.add(id, 0, false);
    if (!storage::commit(path, temp, id, payload, stamp)) {
        if (!old) {
            index.erase(id);
        }
        return ErrorCode::io_error;
    }
    index.used = index.used - old_bytes + bytes;
    if (pinned) {
        index.pinned_bytes = index.pinned_bytes - old_bytes + bytes;
    }
    entry.bytes = bytes;
    index.promote(entry);
    index.latest = stamp;
    return cache.trim(true);
}

ErrorCode DiskCache::get(Key128 key, std::vector<std::byte>& out) {
    auto& cache = *impl_;
    auto& index = cache.index;
    const Id id{key, cache.model};
    auto* entry = index.find(id);
    if (!entry) {
        return index.absent(key);
    }
    const auto path = cache.path(id);
    std::vector<std::byte> candidate;
    const auto result = storage::read(path, id, entry->bytes, &candidate);
    if (result == ErrorCode::corrupt || result == ErrorCode::model_mismatch) {
        std::error_code ec;
        fs::remove(path, ec);
        if (ec) {
            return ErrorCode::io_error;
        }
        index.erase(id);
        return storage::sync_directory(cache.directory) ? result : ErrorCode::io_error;
    }
    if (result == ErrorCode::miss) {
        index.erase(id);
    }
    if (result != ErrorCode::ok) {
        return result;
    }
    if (!cache.touch(id)) {
        return ErrorCode::io_error;
    }
    index.promote(*entry);
    out.swap(candidate);
    return ErrorCode::ok;
}

ErrorCode DiskCache::pin(Key128 key) {
    auto& cache = *impl_;
    auto& index = cache.index;
    auto* entry = index.find({key, cache.model});
    if (!entry) {
        return index.absent(key);
    }
    if (entry->position) {
        index.order.erase(*entry->position);
        entry->position.reset();
        index.pinned_bytes += entry->bytes;
    }
    return ErrorCode::ok;
}

ErrorCode DiskCache::unpin(Key128 key) {
    auto& cache = *impl_;
    auto& index = cache.index;
    const Id id{key, cache.model};
    auto* entry = index.find(id);
    if (!entry) {
        return index.absent(key);
    }
    if (entry->pinned()) {
        if (!cache.touch(id)) {
            return ErrorCode::io_error;
        }
        entry->position = index.order.insert(index.order.begin(), id);
        index.pinned_bytes -= entry->bytes;
    }
    return ErrorCode::ok;
}

ErrorCode DiskCache::recover_directory() {
    try {
        return impl_->recover();
    } catch (const fs::filesystem_error&) {
        return ErrorCode::io_error;
    }
}

std::uint64_t DiskCache::used_bytes() const noexcept { return impl_->index.used; }
std::size_t DiskCache::size() const noexcept { return impl_->index.entries.size(); }

} // namespace prompt_cache
