// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace hpr {

class HazardGuard;
class EpochGuard;
template<class T, class Domain> class ReadMostlyCell;

namespace detail {

inline constexpr std::size_t max_slots = 64;
inline constexpr std::size_t bag_capacity = 128;
inline constexpr std::size_t scan_interval = 64;

static_assert(std::atomic<bool>::is_always_lock_free);
static_assert(std::atomic<const void*>::is_always_lock_free);
static_assert(std::atomic<std::uint64_t>::is_always_lock_free);

struct Retired {
    const void* address;
    void (*dispose)(const void*) noexcept;

    template<class T>
    static Retired from(T* p) noexcept {
        static_assert(std::is_nothrow_destructible_v<T>);
        return {p, [](const void* q) noexcept { delete static_cast<const T*>(q); }};
    }
};

struct Bag {
    std::array<Retired, bag_capacity> entries;
    std::size_t size = 0;

    bool full() const noexcept { return size == bag_capacity; }

    void drain() noexcept {
        while (size != 0) {
            const auto& item = entries[--size];
            item.dispose(item.address);
        }
    }
};

struct Hazards {
    using Guard = HazardGuard;
    using List = Bag;
    struct alignas(64) Slot {
        std::atomic<bool> claimed{false};
        std::atomic<const void*> hazard{nullptr};
    };

    // A cell reader is between announcing its intent and naming its snapshot.
    inline static const char entering = 0;

    void append(List& list, Retired item) noexcept {
        list.entries[list.size++] = item;
    }

    void scan(List& list, const Slot* slots, std::size_t count) noexcept {
        // All entries were unlinked before this snapshot of the registry.
        // Never skip a slot based on its independently changing claimed flag.
        std::array<const void*, max_slots> protected_set;
        std::size_t used = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const void* p = slots[i].hazard.load(std::memory_order_seq_cst);
            if (p == &entering) return;
            if (p) protected_set[used++] = p;
        }

        std::size_t kept = 0;
        for (std::size_t i = 0; i < list.size; ++i) {
            const auto item = list.entries[i];
            std::size_t j = 0;
            while (j < used && protected_set[j] != item.address) ++j;
            if (j == used) item.dispose(item.address);
            else list.entries[kept++] = item;
        }
        list.size = kept;
    }
};

struct Epochs {
    using Guard = EpochGuard;
    using Stamp = std::uint64_t;
    static constexpr Stamp inactive = (std::numeric_limits<Stamp>::max)();

    struct alignas(64) Slot {
        std::atomic<bool> claimed{false};
        std::atomic<Stamp> pinned{inactive};
    };

    struct EpochBag : Bag {
        Stamp stamp = 0;
    };
    struct List {
        std::array<EpochBag, 3> bags;
        bool full() const noexcept {
            for (const auto& bag : bags) if (bag.full()) return true;
            return false;
        }
        void drain() noexcept {
            for (auto& bag : bags) bag.drain();
        }
    };

    alignas(64) std::atomic<Stamp> current{0};

    void append(List& list, Retired item) noexcept {
        // Sample after unlink. A delayed writer can only assign a later epoch.
        const auto now = current.load(std::memory_order_seq_cst);
        auto& bag = list.bags[now % 3];
        if (bag.stamp != now) {
            // Reusing an index implies at least three advances since its last use.
            bag.drain();
            bag.stamp = now;
        }
        bag.entries[bag.size++] = item;
    }

    void advance(const Slot* slots, std::size_t count) noexcept {
        auto now = current.load(std::memory_order_seq_cst);
        if (now == inactive - 1) return; // Saturate instead of wrapping.
        for (std::size_t i = 0; i < count; ++i) {
            const auto pin = slots[i].pinned.load(std::memory_order_seq_cst);
            if (pin != inactive && pin != now) return;
        }
        current.compare_exchange_strong(now, now + 1, std::memory_order_seq_cst);
    }

    void scan(List& list, const Slot* slots, std::size_t count) noexcept {
        // Two attempts allow a single scan to finish an uncontended grace period.
        advance(slots, count);
        advance(slots, count);
        const auto now = current.load(std::memory_order_seq_cst);
        for (auto& bag : list.bags) {
            if (now - bag.stamp >= 2) bag.drain();
        }
    }
};

template<class Scheme>
class Domain {
    using Slot = typename Scheme::Slot;
    using List = typename Scheme::List;

    static std::size_t checked_size(std::size_t n) {
        if (n == 0 || n > max_slots) throw std::invalid_argument("invalid slot count");
        return n;
    }

    Scheme scheme_;
    const std::size_t count_;
    std::unique_ptr<Slot[]> slots_;
    std::unique_ptr<List[]> lists_;

    std::size_t claim() {
        for (std::size_t i = 0; i < count_; ++i) {
            bool expected = false;
            if (slots_[i].claimed.compare_exchange_strong(expected, true,
                                                         std::memory_order_acq_rel)) {
                return i;
            }
        }
        throw std::length_error("no free reclamation slot");
    }

public:
    using Guard = typename Scheme::Guard;
    static constexpr std::size_t max_threads = max_slots;
    static constexpr std::size_t entries_per_bag = bag_capacity;

    explicit Domain(std::size_t slots = max_slots)
        : count_(checked_size(slots)), slots_(std::make_unique<Slot[]>(count_)),
          lists_(std::make_unique<List[]>(count_)) {}

    Domain(const Domain&) = delete;
    Domain& operator=(const Domain&) = delete;
    ~Domain() {
        if (!reclaim_all()) std::terminate();
    }

    // A non-transferable registration owns its slot's list, including any
    // survivors from a previous owner. Only this thread may mutate the list.
    class Thread {
        friend class Domain;
        friend Guard;
        template<class, class> friend class ::hpr::ReadMostlyCell;

        Domain& domain_;
        const std::size_t index_;
        bool guarded_ = false;
        std::size_t since_scan_ = 0;

        explicit Thread(Domain& domain) : domain_(domain), index_(domain.claim()) {}

        Slot& slot() noexcept { return domain_.slots_[index_]; }
        List& list() noexcept { return domain_.lists_[index_]; }
        Scheme& scheme() noexcept { return domain_.scheme_; }

        void check_domain(const Domain& expected) const {
            if (&domain_ != &expected) throw std::invalid_argument("wrong domain");
        }

        void enter() {
            if (guarded_) throw std::logic_error("registration already guarded");
            guarded_ = true;
        }

        bool prepare() noexcept {
            if (list().full()) scan();
            return !list().full();
        }

        void append(Retired item) noexcept {
            scheme().append(list(), item);
            if (++since_scan_ == scan_interval) scan();
        }

    public:
        Thread(const Thread&) = delete;
        Thread& operator=(const Thread&) = delete;
        ~Thread() {
            if (guarded_) std::terminate();
            slot().claimed.store(false, std::memory_order_release);
        }

        // The caller retains responsibility for an unlinked object on failure.
        template<class T>
        [[nodiscard]] bool try_retire(T* p) noexcept {
            if (!p) return true;
            if (!prepare()) return false;
            // The caller's unlink may be acq_rel. Order it before any
            // subsequent epoch sample or hazard scan in the SC order.
            std::atomic_thread_fence(std::memory_order_seq_cst);
            append(Retired::from(p));
            return true;
        }

        void scan() noexcept {
            since_scan_ = 0;
            scheme().scan(list(), domain_.slots_.get(), domain_.count_);
        }
    };

    [[nodiscard]] Thread register_thread() { return Thread(*this); }

    // Shutdown only. Stop new registrations before calling this function.
    [[nodiscard]] bool reclaim_all() noexcept {
        for (std::size_t i = 0; i < count_; ++i) {
            if (slots_[i].claimed.load(std::memory_order_acquire)) return false;
        }
        for (std::size_t i = 0; i < count_; ++i) lists_[i].drain();
        return true;
    }
};

} // namespace detail

using HazardDomain = detail::Domain<detail::Hazards>;
using EpochDomain = detail::Domain<detail::Epochs>;

class HazardGuard {
    HazardDomain::Thread& thread_;
    std::atomic<const void*>& hazard_;

public:
    explicit HazardGuard(HazardDomain::Thread& thread)
        : thread_(thread), hazard_(thread.slot().hazard) {
        thread_.enter();
    }
    HazardGuard(const HazardGuard&) = delete;
    HazardGuard& operator=(const HazardGuard&) = delete;
    ~HazardGuard() {
        hazard_.store(nullptr, std::memory_order_release);
        thread_.guarded_ = false;
    }

    // Reprotecting replaces any previous protection. The SC store and reload
    // order publication against a concurrent unlink followed by a scan.
    template<class T>
    [[nodiscard]] T* protect(const std::atomic<T*>& source) noexcept {
        T* candidate = source.load(std::memory_order_acquire);
        for (;;) {
            hazard_.store(candidate, std::memory_order_seq_cst);
            T* observed = source.load(std::memory_order_seq_cst);
            if (observed == candidate) return observed;
            candidate = observed;
        }
    }

    // Wait-free cell path. If the load precedes unlink, a subsequent scan
    // must see the marker, the actual pointer, or a later release of protection.
    template<class T>
    [[nodiscard]] T* protect_snapshot(const std::atomic<T*>& source) noexcept {
        hazard_.store(&detail::Hazards::entering, std::memory_order_seq_cst);
        T* p = source.load(std::memory_order_seq_cst);
        hazard_.store(p, std::memory_order_release);
        return p;
    }
};

class EpochGuard {
    EpochDomain::Thread& thread_;

public:
    explicit EpochGuard(EpochDomain::Thread& thread) : thread_(thread) {
        thread_.enter();
        // A stale pin is conservative. Publish before loading any protected
        // pointer, so a reader of an old value blocks the second advance.
        const auto now = thread_.scheme().current.load(std::memory_order_seq_cst);
        thread_.slot().pinned.store(now, std::memory_order_seq_cst);
    }
    EpochGuard(const EpochGuard&) = delete;
    EpochGuard& operator=(const EpochGuard&) = delete;
    ~EpochGuard() {
        thread_.slot().pinned.store(detail::Epochs::inactive, std::memory_order_release);
        thread_.guarded_ = false;
    }

    template<class T>
    [[nodiscard]] T* protect(const std::atomic<T*>& source) const noexcept {
        return source.load(std::memory_order_seq_cst);
    }

    template<class T>
    [[nodiscard]] T* protect_snapshot(const std::atomic<T*>& source) const noexcept {
        return protect(source);
    }
};

} // namespace hpr
