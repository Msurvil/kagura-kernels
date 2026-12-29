// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

namespace seqlock_rcu {

template <class T>
class RcuBox;

// One writer owns update(), collect() and pending() across the whole domain.
// Readers may register and unregister concurrently with that writer.
class QsbrDomain {
    using Epoch = std::uint64_t;
    static_assert(std::atomic<Epoch>::is_always_lock_free);

    struct alignas(64) Slot {
        std::atomic<Epoch> observed{0}; // 0 = offline, 1 = initial epoch
    };

    struct Retired {
        Epoch epoch;
        std::unique_ptr<const void, void (*)(const void*)> object;
    };

    const std::size_t capacity_;
    std::unique_ptr<Slot[]> slots_;
    std::deque<Retired> retired_;
    alignas(64) std::atomic<Epoch> epoch_{1};

    std::size_t reclaim(std::size_t budget) noexcept {
        if (retired_.empty()) {
            return 0;
        }
        auto safe = epoch_.load(std::memory_order_relaxed);
        for (std::size_t i = 0; i < capacity_; ++i) {
            const auto seen = slots_[i].observed.load(std::memory_order_seq_cst);
            if (seen != 0 && seen < safe) {
                safe = seen;
            }
        }
        std::size_t freed = 0;
        while (freed < budget && !retired_.empty() && retired_.front().epoch <= safe) {
            retired_.pop_front();
            ++freed;
        }
        return freed;
    }

    template <class T>
    friend class RcuBox;

    template <class T>
    void publish(std::atomic<T*>& current, std::unique_ptr<T> next) {
        // Reserve queue space before changing ownership. Allocation failure
        // leaves the published object intact. Only this writer changes current.
        T* old = current.load(std::memory_order_relaxed);
        const auto epoch = epoch_.load(std::memory_order_relaxed);
        if (old) {
            if (epoch == (std::numeric_limits<Epoch>::max)()) {
                throw std::overflow_error("QSBR epoch exhausted");
            }
            auto destroy = [](const void* p) { delete static_cast<const T*>(p); };
            retired_.push_back({epoch + 1, {nullptr, destroy}});
        }
        current.store(next.release(), std::memory_order_release);
        if (old) {
            retired_.back().object.reset(old);
            // Acquiring this epoch makes the replacement visible to all reads
            // following a tick, even when they address a different box.
            epoch_.store(epoch + 1, std::memory_order_seq_cst);
        }
        // A delayed reader can create a large backlog. Bound cleanup per swap.
        reclaim(8);
    }

public:
    class Reader {
        friend class QsbrDomain;
        template <class T>
        friend class RcuBox;

        QsbrDomain& domain_;
        Slot* slot_;
        Epoch seen_;

        Reader(QsbrDomain& domain, Slot& slot) noexcept
            : domain_(domain), slot_(&slot),
              seen_(domain.epoch_.load(std::memory_order_seq_cst)) {
            slot_->observed.store(seen_, std::memory_order_release);
        }

    public:
        Reader(const Reader&) = delete;
        Reader& operator=(const Reader&) = delete;

        ~Reader() {
            if (slot_) {
                domain_.unregister_thread(*this);
            }
        }

        // Drop ALL borrowed pointers from this domain before reporting.
        void quiescent_state() noexcept {
            assert(slot_);
            const auto now = domain_.epoch_.load(std::memory_order_acquire);
            if (now != seen_) {
                seen_ = now;
                slot_->observed.store(now, std::memory_order_release);
            }
        }
    };

    explicit QsbrDomain(std::size_t capacity = 64)
        : capacity_(capacity), slots_(std::make_unique<Slot[]>(capacity)) {}

    [[nodiscard]] Reader register_thread() {
        for (std::size_t i = 0; i < capacity_; ++i) {
            Epoch offline = 0;
            // In the SC order either a writer's scan sees this claim (or a
            // later report), or its epoch publication precedes the new
            // reader's initial epoch load. This closes the registration race.
            if (slots_[i].observed.compare_exchange_strong(
                    offline, 1, std::memory_order_seq_cst, std::memory_order_relaxed)) {
                return Reader(*this, slots_[i]);
            }
        }
        throw std::length_error("QSBR reader capacity exhausted");
    }

    void unregister_thread(Reader& reader) noexcept {
        assert(&reader.domain_ == this && reader.slot_);
        reader.slot_->observed.store(0, std::memory_order_seq_cst);
        reader.slot_ = nullptr;
    }

    [[nodiscard]] std::size_t pending() const noexcept { return retired_.size(); }

    std::size_t collect() noexcept { return reclaim(retired_.size()); }
};

template <class T>
class RcuBox {
    static_assert(std::atomic<T*>::is_always_lock_free);

    QsbrDomain& domain_;
    std::atomic<T*> current_;

public:
    explicit RcuBox(QsbrDomain& domain, std::unique_ptr<T> initial = {}) noexcept
        : domain_(domain), current_(initial.release()) {}

    // The box must outlive all users of its current snapshot.
    ~RcuBox() { delete current_.load(std::memory_order_relaxed); }

    [[nodiscard]] const T* read([[maybe_unused]] const QsbrDomain::Reader& reader) const noexcept {
        assert(&reader.domain_ == &domain_ && reader.slot_);
        return current_.load(std::memory_order_acquire);
    }

    void update(std::unique_ptr<T> next) { domain_.publish(current_, std::move(next)); }
};

} // namespace seqlock_rcu
