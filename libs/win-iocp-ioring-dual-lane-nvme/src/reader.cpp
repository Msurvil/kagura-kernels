// SPDX-License-Identifier: MIT
#include "queue.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace nvme {
namespace {

using Region = std::span<std::byte>;

std::uintptr_t address(Region region) noexcept {
    return reinterpret_cast<std::uintptr_t>(region.data());
}

bool aligned(Region region) noexcept {
    return !region.empty() && region.size() <= UINT32_MAX &&
           address(region) % alignment == 0 && region.size() % alignment == 0;
}

bool contains(Region region, Region part) noexcept {
    return part.size() <= region.size() && address(part) >= address(region) &&
           address(part) - address(region) <= region.size() - part.size();
}

struct State {
    Request request{};
    Result result{};
    std::size_t issued = 0;
    std::size_t pending = 0;
    State* next = nullptr;
};

struct Slot {
    State* owner = nullptr;
    std::size_t position = 0;
    std::uint32_t bytes = 0;
    bool cancelling = false;
};

class Stream {
public:
    Stream(std::unique_ptr<detail::Queue> queue, Region region, const Options& options,
           bool background)
        : queue_(std::move(queue)), region_(region), background_(background),
          chunk_size_(options.chunk_size), pool_(options.max_requests), slots_(options.queue_depth) {
        for (auto& state : pool_) {
            state.next = free_;
            free_ = &state;
        }
        poller_ = std::thread(&Stream::run, this);
    }

    ~Stream() {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        queue_->wake();
        poller_.join();
    }

    Submit submit(const Request& request) noexcept {
        if (!request.handler || !aligned(request.buffer) || !contains(region_, request.buffer) ||
            request.offset % alignment != 0 || request.offset > INT64_MAX - request.buffer.size())
            return Submit::invalid;
        {
            std::lock_guard lock(mutex_);
            if (stale(request)) return Submit::stale;
            if (!free_ || stopping_) return Submit::full;
            auto* state = free_;
            free_ = free_->next;
            *state = State{request};
            if (tail_) tail_->next = state;
            else head_ = state;
            tail_ = state;
            ++outstanding_;
        }
        queue_->wake();
        return Submit::accepted;
    }

    void wait_idle() {
        std::unique_lock lock(mutex_);
        idle_.wait(lock, [this] { return !outstanding_; });
    }

    std::uint64_t generation() const noexcept { return generation_.load(); }

    std::uint64_t advance() noexcept {
        const auto next = generation_.fetch_add(1) + 1;
        queue_->wake();
        return next;
    }

private:
    bool stale(const Request& request) const noexcept {
        return background_ && request.generation != generation();
    }

    State* take() noexcept {
        std::lock_guard lock(mutex_);
        auto* state = head_;
        if (state) {
            head_ = state->next;
            if (!head_) tail_ = nullptr;
        }
        return state;
    }

    // A state belongs exclusively to the poller from take() through on_done.
    // Even cancelled states retain their buffers until the last kernel completion.
    void finish(State& state) noexcept {
        if (stale(state.request)) state.result.status = Status::cancelled;
        state.request.handler->on_done(state.request.id, state.result);
        std::lock_guard lock(mutex_);
        state.next = free_;
        free_ = &state;
        if (--outstanding_ == 0) idle_.notify_all();
    }

    void cancel_stale() noexcept {
        const auto current = generation();
        if (observed_ == current) return;
        observed_ = current;
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            auto& slot = slots_[i];
            if (slot.owner && !slot.cancelling && stale(slot.owner->request)) {
                slot.cancelling = true;
                queue_->cancel(i);
            }
        }
    }

    void fill() noexcept {
        for (;;) {
            if (background_) cancel_stale();
            if (!issuing_) issuing_ = take();
            if (!issuing_) return;
            auto& state = *issuing_;
            const auto& req = state.request;
            if (stale(req)) state.result.status = Status::cancelled;
            if (state.result.status == Status::success) {
                auto it = std::find_if(slots_.begin(), slots_.end(),
                                       [](const Slot& s) { return !s.owner; });
                if (it == slots_.end()) return;
                const auto length = static_cast<std::uint32_t>(
                    std::min(chunk_size_, req.buffer.size() - state.issued));
                const auto index = static_cast<std::size_t>(it - slots_.begin());
                const auto error = queue_->read(index, req.buffer.data() + state.issued,
                                                length, req.offset + state.issued);
                if (error == 0) {
                    *it = Slot{&state, state.issued, length};
                    ++state.pending;
                    state.issued += length;
                    if (state.issued < req.buffer.size()) continue;
                } else {
                    state.result.status = Status::io_error;
                    state.result.native_error = error;
                }
            }
            issuing_ = nullptr;
            if (!state.pending) finish(state);
        }
    }

    void complete(detail::Completion completion) noexcept {
        const auto slot = std::exchange(slots_[completion.slot], Slot{});
        auto& state = *slot.owner;
        const auto& req = state.request;
        auto& result = state.result;
        if (stale(req)) result.status = Status::cancelled;
        if (result.status == Status::success) {
            if (completion.error) {
                result.status = Status::io_error;
                result.native_error = completion.error;
            } else if (completion.bytes != slot.bytes) {
                result.status = Status::short_read;
            } else {
                result.bytes += slot.bytes;
                req.handler->on_chunk(req.id, static_cast<std::uint32_t>(slot.position / chunk_size_),
                                      req.offset + slot.position, slot.bytes,
                                      req.buffer.data() + slot.position);
            }
        }
        if (--state.pending == 0 && issuing_ != &state) finish(state);
    }

    void run() noexcept {
        for (;;) {
            fill();
            {
                std::lock_guard lock(mutex_);
                if (stopping_ && !outstanding_) return;
            }
            auto completion = queue_->wait();
            if (completion.slot != detail::wake_slot) complete(completion);
        }
    }

    std::unique_ptr<detail::Queue> queue_;
    Region region_;
    bool background_;
    std::size_t chunk_size_;
    std::atomic<std::uint64_t> generation_{1};

    // Bounded intrusive FIFO and free list. No locks held over I/O or callbacks.
    std::mutex mutex_;
    std::condition_variable idle_;
    std::vector<State> pool_;
    State* free_ = nullptr;
    State* head_ = nullptr;
    State* tail_ = nullptr;
    std::size_t outstanding_ = 0;
    bool stopping_ = false;

    // Poller-only state. At most one request is partially issued.
    State* issuing_ = nullptr;
    std::vector<Slot> slots_;
    std::uint64_t observed_ = 1;
    std::thread poller_;
};
} // namespace

struct Reader::Impl {
    Impl(detail::Queues queues, Region foreground, Region background, const Options& options)
        : backend(queues.backend), demand(std::move(queues.demand), foreground, options, false),
          prefetch(std::move(queues.prefetch), background, options, true) {}

    Stream& stream(Lane lane) noexcept { return lane == Lane::Demand ? demand : prefetch; }

    Backend backend;
    Stream demand;
    Stream prefetch;
};

Reader::Reader(const char* path, Region demand, Region prefetch, Options options) {
    if (!path || !*path || !aligned(demand) || !aligned(prefetch) ||
        (address(demand) < address(prefetch) + prefetch.size() &&
         address(prefetch) < address(demand) + demand.size()))
        throw std::invalid_argument("expected a path and two disjoint 4 KiB aligned regions");
    if (!options.chunk_size || options.chunk_size % alignment || options.chunk_size > UINT32_MAX ||
        !options.queue_depth || options.queue_depth > 256 || !options.max_requests)
        throw std::invalid_argument("invalid chunk size, queue depth or request limit");
    impl_ = std::make_unique<Impl>(detail::open_queues(path, demand, prefetch, options),
                                   demand, prefetch, options);
}

Reader::~Reader() { cancel_prefetch(); }
Backend Reader::backend() const noexcept { return impl_->backend; }
Submit Reader::submit(Lane lane, Request request) noexcept {
    return impl_->stream(lane).submit(request);
}
std::uint64_t Reader::prefetch_generation() const noexcept { return impl_->prefetch.generation(); }
std::uint64_t Reader::cancel_prefetch() noexcept { return impl_->prefetch.advance(); }
void Reader::wait_idle(Lane lane) { impl_->stream(lane).wait_idle(); }

} // namespace nvme
