// SPDX-License-Identifier: MIT
#pragma once

#include "reclaimer.hpp"

namespace hpr {

template<class T, class Domain = HazardDomain>
class ReadMostlyCell {
    static_assert(std::atomic<T*>::is_always_lock_free);
    static_assert(std::is_nothrow_destructible_v<T>);
    using Thread = typename Domain::Thread;

    Domain& domain_;
    std::atomic<T*> current_;

public:
    ReadMostlyCell(Domain& domain, std::unique_ptr<T> initial)
        : domain_(domain), current_(initial.release()) {
        if (!current_.load(std::memory_order_relaxed)) {
            throw std::invalid_argument("null initial snapshot");
        }
    }

    ReadMostlyCell(const ReadMostlyCell&) = delete;
    ReadMostlyCell& operator=(const ReadMostlyCell&) = delete;
    // Destruction requires quiescence, just like destroying the domain.
    ~ReadMostlyCell() { delete current_.load(std::memory_order_relaxed); }

    class View {
        friend class ReadMostlyCell;
        typename Domain::Guard guard_;
        const T* snapshot_;

        View(Thread& thread, const std::atomic<T*>& source)
            : guard_(thread), snapshot_(guard_.protect_snapshot(source)) {}

    public:
        const T* operator->() const noexcept { return snapshot_; }
        const T& operator*() const noexcept { return *snapshot_; }
    };

    [[nodiscard]] View read(Thread& thread) const {
        thread.check_domain(domain_);
        return View(thread, current_);
    }

    // Reserve room before exchanging. On backpressure both owners are intact.
    [[nodiscard]] bool try_store(Thread& thread, std::unique_ptr<T>& next) {
        thread.check_domain(domain_);
        if (!next) throw std::invalid_argument("null replacement");
        if (!thread.prepare()) return false;
        T* old = current_.exchange(next.release(), std::memory_order_seq_cst);
        thread.append(detail::Retired::from(old));
        return true;
    }
};

} // namespace hpr
