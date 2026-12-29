#pragma once

#include <split_reap/engine.hpp>

#include <mutex>

namespace split_reap::detail {

using Timeout = std::chrono::milliseconds;

class Backend {
public:
    virtual ~Backend() = default;
    virtual Submission submit(std::uint64_t offset, std::span<std::byte> destination) = 0;
    virtual std::optional<IoCompletion> reap(Timeout timeout) = 0;
};

// One free list per lane. No lock is held across a read or completion wait.
template<class Slot>
class SlotPool {
public:
    SlotPool(Lane lane, std::size_t depth)
        : lane_(lane), slots_(std::make_unique<Slot[]>(depth)) {
        for (std::size_t i = 0; i < depth; ++i) {
            slots_[i].next = free_;
            free_ = &slots_[i];
        }
    }

    Slot* acquire() {
        std::lock_guard lock(mutex_);
        if (!free_) {
            return nullptr;
        }
        auto* slot = free_;
        free_ = slot->next;
        slot->next = nullptr;
        if (++sequence_ == 0) {
            ++sequence_;
        }
        slot->completion = IoCompletion{IoToken{lane_, sequence_}, 0, {}};
        ++in_use_;
        return slot;
    }

    void release(Slot* slot) {
        std::lock_guard lock(mutex_);
        slot->next = free_;
        free_ = slot;
        --in_use_;
    }

    // Called only after client threads have stopped using the engine.
    bool drained() const noexcept { return in_use_ == 0; }

private:
    Lane lane_;
    std::unique_ptr<Slot[]> slots_;
    Slot* free_ = nullptr;
    std::mutex mutex_;
    std::uint64_t sequence_ = 0;
    std::size_t in_use_ = 0;
};

struct FileLanes {
    std::unique_ptr<Backend> foreground;
    std::unique_ptr<Backend> background;
};

FileLanes open_file(const std::filesystem::path& path, QueueDepths depths);

} // namespace split_reap::detail
