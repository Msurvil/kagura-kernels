// SPDX-License-Identifier: MIT
#include <numa/slab_pool.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>
#else
#error "This pool supports Linux and Windows"
#endif

namespace numa {

std::optional<std::uint64_t> available_ram_bytes() noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
        return status.ullAvailPhys;
    }
#else
    auto* file = std::fopen("/proc/meminfo", "r");
    if (!file) {
        return std::nullopt;
    }
    std::optional<std::uint64_t> result;
    char line[256];
    constexpr std::string_view key = "MemAvailable:";
    while (std::fgets(line, sizeof(line), file)) {
        std::string_view field(line);
        if (!field.starts_with(key)) {
            continue;
        }
        field.remove_prefix(key.size());
        const auto start = field.find_first_not_of(" \t");
        if (start != field.npos) {
            std::uint64_t kib{};
            const auto [end, error] = std::from_chars(field.data() + start,
                                                      field.data() + field.size(), kib);
            if (error == std::errc{} && std::string_view(end).starts_with(" kB") &&
                kib <= std::numeric_limits<std::uint64_t>::max() / 1024) {
                result = kib * 1024;
            }
        }
        break;
    }
    std::fclose(file);
    return result;
#endif
    return std::nullopt;
}

namespace detail {

constexpr auto smallest = PinnedSlabPool::min_slab_bytes;
constexpr auto largest = PinnedSlabPool::max_slab_bytes;

constexpr std::size_t bin_index(std::size_t bytes) noexcept {
    return static_cast<std::size_t>(std::bit_width(bytes / smallest) - 1);
}

constexpr std::size_t class_count = bin_index(largest) + 1;

struct Layout {
    explicit Layout(std::size_t requested) {
        if (requested != 4096 && requested != 65536 && requested != 2 * 1024 * 1024) {
            throw std::invalid_argument("Alignment must be 4 KiB, 64 KiB or 2 MiB");
        }
#ifdef _WIN32
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        page_size = info.dwPageSize;
        // VirtualAlloc reservation bases are allocation-granularity aligned.
        if (requested > info.dwAllocationGranularity) {
            padding = requested - info.dwAllocationGranularity;
        }
#else
        const long page = ::sysconf(_SC_PAGESIZE);
        page_size = page > 0 ? static_cast<std::size_t>(page) : 0;
#endif
        // Never share a locked page with an adjacent allocation.
        alignment = std::max(requested, page_size);
    }

    std::size_t alignment;
    std::size_t page_size;
#ifdef _WIN32
    std::size_t padding{};
#endif
};

// Metadata lives outside the payload so every byte is available to the caller.
struct Block {
    Block(std::size_t capacity, const Layout& layout) noexcept : bytes(capacity) {
#ifdef _WIN32
        // Keep the reservation base for MEM_RELEASE. Commit only the aligned slab.
        std::size_t space = bytes + layout.padding;
        base = VirtualAlloc(nullptr, space, MEM_RESERVE, PAGE_NOACCESS);
        void* aligned = base;
        if (base && std::align(layout.alignment, bytes, aligned, space)) {
            data = static_cast<std::byte*>(VirtualAlloc(aligned, bytes, MEM_COMMIT, PAGE_READWRITE));
        }
#else
        void* ptr = nullptr;
        if (::posix_memalign(&ptr, layout.alignment, bytes) == 0) {
            data = static_cast<std::byte*>(ptr);
        }
#endif
    }

    Block(const Block&) = delete;
    Block& operator=(const Block&) = delete;

    ~Block() {
        if (pinned) {
            unlock();
        }
#ifdef _WIN32
        if (base) {
            VirtualFree(base, 0, MEM_RELEASE);
        }
#else
        std::free(data);
#endif
    }

    bool try_pin() noexcept {
#ifdef _WIN32
        pinned = VirtualLock(data, bytes) != 0;
#else
        pinned = ::mlock(data, bytes) == 0;
#endif
        return pinned;
    }

    bool unlock() noexcept {
#ifdef _WIN32
        pinned = VirtualUnlock(data, bytes) == 0;
#else
        pinned = ::munlock(data, bytes) != 0;
#endif
        return !pinned;
    }

    const std::size_t bytes;
    std::byte* data{};
#ifdef _WIN32
    void* base{};
#endif
    Block* next{};
    bool pinned{};
};

struct Bin {
    Block* unlocked{};
    Block* locked{};
};

struct PoolState {
    PoolState(std::size_t total, std::size_t locked, std::size_t alignment)
        : total_limit(total), pin_limit(locked), layout(alignment) {}

    // The mutex covers OS calls as well as counters. No allocation or lock can
    // be in flight against the same remaining budget on a different thread.
    std::mutex mutex;
    const std::size_t total_limit;
    const std::size_t pin_limit;
    const Layout layout;
    std::array<Bin, class_count> bins{};
    PoolStats usage{};
    bool closed{};

    Block* pop(Block*& head) noexcept {
        Block* block = head;
        head = block->next;
        block->next = nullptr;
        usage.cached_bytes -= block->bytes;
        return block;
    }

    void discard(Block* block) noexcept {
        usage.allocated_bytes -= block->bytes;
        if (block->pinned) {
            usage.pinned_bytes -= block->bytes;
        }
        delete block;
    }

    // Reclaim larger entries first under pressure. Only misses and explicit
    // trimming walk the bins. Hits and returns touch a single list head.
    void trim_to(std::size_t target) noexcept {
        for (auto it = bins.rbegin(); it != bins.rend() && usage.allocated_bytes > target; ++it) {
            for (auto* head : {&it->unlocked, &it->locked}) {
                while (*head && usage.allocated_bytes > target) {
                    discard(pop(*head));
                }
            }
        }
    }

    Block* recycle(std::size_t bytes, bool try_lock) noexcept {
        auto& bin = bins[bin_index(bytes)];
        if (!bin.locked && !bin.unlocked) {
            return nullptr;
        }
        auto& preferred = try_lock ? bin.locked : bin.unlocked;
        auto& alternate = try_lock ? bin.unlocked : bin.locked;
        Block* block = pop(preferred ? preferred : alternate);
        if (!try_lock && block->pinned) {
            if (!block->unlock()) {
                discard(block);
                return nullptr;
            }
            usage.pinned_bytes -= bytes;
        }
        ++usage.recycle_hits;
        return block;
    }

    Block* allocate(std::size_t bytes) noexcept {
        const auto active_bytes = usage.allocated_bytes - usage.cached_bytes;
        if (bytes > total_limit - active_bytes) {
            return nullptr;
        }
        trim_to(total_limit - bytes);
        auto* block = new (std::nothrow) Block(bytes, layout);
        if (!block || !block->data) {
            delete block;
            return nullptr;
        }
        usage.allocated_bytes += bytes;
        usage.peak_bytes = std::max(usage.peak_bytes, usage.allocated_bytes);
        return block;
    }

    Block* acquire(std::size_t bytes, bool try_lock) noexcept {
        std::lock_guard guard(mutex);
        auto* block = recycle(bytes, try_lock);
        if (!block) {
            block = allocate(bytes);
            if (!block) {
                return nullptr;
            }
        }

        if (try_lock && !block->pinned) {
            if (bytes <= pin_limit - usage.pinned_bytes && layout.page_size != 0 &&
                bytes % layout.page_size == 0 && block->try_pin()) {
                usage.pinned_bytes += bytes;
            } else {
                ++usage.pin_fallbacks;
            }
        }
        ++usage.active_slabs;
        return block;
    }

    void release(Block* block) noexcept {
        std::lock_guard guard(mutex);
        --usage.active_slabs;
        if (closed) {
            discard(block);
            return;
        }
        auto& bin = bins[bin_index(block->bytes)];
        auto& head = block->pinned ? bin.locked : bin.unlocked;
        block->next = head;
        head = block;
        usage.cached_bytes += block->bytes;
    }
};

} // namespace detail

AlignedSlab::AlignedSlab(const std::shared_ptr<detail::PoolState>& owner,
                         detail::Block* block) noexcept : owner_(owner), block_(block) {}

AlignedSlab::~AlignedSlab() {
    reset();
}

AlignedSlab::AlignedSlab(AlignedSlab&& other) noexcept
    : owner_(std::move(other.owner_)), block_(std::exchange(other.block_, nullptr)) {}

AlignedSlab& AlignedSlab::operator=(AlignedSlab&& other) noexcept {
    if (this != &other) {
        reset();
        owner_ = std::move(other.owner_);
        block_ = std::exchange(other.block_, nullptr);
    }
    return *this;
}

std::byte* AlignedSlab::data() noexcept {
    return block_ ? block_->data : nullptr;
}

const std::byte* AlignedSlab::data() const noexcept {
    return block_ ? block_->data : nullptr;
}

std::size_t AlignedSlab::size() const noexcept {
    return block_ ? block_->bytes : 0;
}

bool AlignedSlab::is_pinned() const noexcept {
    return block_ && block_->pinned;
}

void AlignedSlab::reset() noexcept {
    if (block_) {
        owner_->release(std::exchange(block_, nullptr));
        owner_.reset();
    }
}

PinnedSlabPool::PinnedSlabPool(std::size_t max_total_bytes, std::size_t max_pinned_bytes,
                               std::size_t alignment)
    : state_(std::make_shared<detail::PoolState>(max_total_bytes, max_pinned_bytes, alignment)) {}

PinnedSlabPool::~PinnedSlabPool() {
    std::lock_guard guard(state_->mutex);
    state_->closed = true;
    state_->trim_to(0);
}

AlignedSlab PinnedSlabPool::acquire_slab(std::size_t bytes, bool try_lock_pages) noexcept {
    if (!bytes || bytes > max_slab_bytes) {
        return {};
    }
    const auto capacity = std::bit_ceil(std::max(bytes, min_slab_bytes));
    if (auto* block = state_->acquire(capacity, try_lock_pages)) {
        return AlignedSlab(state_, block);
    }
    return {};
}

bool PinnedSlabPool::release_slab(AlignedSlab& slab) noexcept {
    if (slab.owner_ != state_) {
        return false;
    }
    slab.reset();
    return true;
}

std::size_t PinnedSlabPool::trim_unused() noexcept {
    std::lock_guard guard(state_->mutex);
    const auto freed = state_->usage.cached_bytes;
    state_->trim_to(0);
    return freed;
}

PoolStats PinnedSlabPool::stats() const noexcept {
    std::lock_guard guard(state_->mutex);
    return state_->usage;
}

} // namespace numa
