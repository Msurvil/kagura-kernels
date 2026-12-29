#pragma once

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <cancel_gen/prefetch.hpp>

#include <atomic>
#include <cassert>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace cancel_gen::detail {

enum class State { Idle, Submitted, Completed, Canceling, Reclaimed };

struct Slot {
#ifdef _WIN32
    OVERLAPPED overlapped{};
#endif
    State state = State::Idle;
    std::atomic<bool> cancel{false};
    Completion result{};
    std::byte* buffer{};
    Slot* prev{};
    Slot* next{};

    // The completion queue is independent of membership in the quarantine.
    bool issued{}, posted{}, aborted{};
    Slot* next_post{};
};

// A slot belongs to exactly one circular list. An arbitrary completion can
// unlink its own slot even when the oldest cancellation is still outstanding.
struct Ring {
    Slot* head{};
    std::uint32_t count{};

    void push(Slot& slot) noexcept {
        assert(!slot.next && !slot.prev);
        if (!head) {
            slot.prev = slot.next = head = &slot;
        } else {
            slot.prev = head->prev;
            slot.next = head;
            head->prev->next = &slot;
            head->prev = &slot;
        }
        ++count;
    }

    void remove(Slot& slot) noexcept {
        assert(count && slot.next && slot.prev);
        slot.prev->next = slot.next;
        slot.next->prev = slot.prev;
        if (head == &slot) head = slot.next == &slot ? nullptr : slot.next;
        slot.prev = slot.next = nullptr;
        --count;
    }

    Slot* pop() noexcept {
        auto* slot = head;
        remove(*slot);
        return slot;
    }
};

} // namespace cancel_gen::detail

namespace cancel_gen {

struct Prefetcher::Impl {
    using Slot = detail::Slot;
    using State = detail::State;

    explicit Impl(Config);
    ~Impl();

    const Config config;
    std::atomic<std::uint64_t> epoch_gen;
    std::unique_ptr<Slot[]> slots;
    std::unique_ptr<std::byte[]> storage;
    bool manual = true;
    std::atomic<std::uint32_t> pending{0};
    std::thread dispatcher;

    // All list and result mutations are serialized here. No file read, wait
    // for completion, or generation advance takes place under this lock.
    std::mutex mutex;
    bool stopping{};
    detail::Ring free, queued, active, quarantine, ready;
    Slot* first_post{};
    Slot* last_post{};
    Statistics stats{};

    void reclaim(Slot& slot);
    void skip_queued();
    void discard_ready();
    void quarantine_slot(Slot& slot);
    void sweep();
    Slot* start();
    void post(Slot&, std::uint32_t bytes, std::uint32_t error, bool aborted);
    std::size_t drain(std::size_t limit);
    void finish(Slot&);

    void open(const std::filesystem::path&);
    void wake() noexcept;
    void cancel_native(Slot&) noexcept;
    void run();

#ifdef _WIN32
    HANDLE file_handle = INVALID_HANDLE_VALUE;
    HANDLE port{};
    void issue(Slot&);
#else
    int fd = -1;
    std::condition_variable jobs;
    std::thread readers[2];
    void read_jobs();
#endif
};

} // namespace cancel_gen
