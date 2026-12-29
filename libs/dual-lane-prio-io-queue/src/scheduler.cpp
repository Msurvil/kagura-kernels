// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace dual_lane::detail {

Request::Request(std::weak_ptr<Channel> channel, std::shared_ptr<Lifetime> counters,
                 std::uint64_t start, std::size_t length, std::uint64_t generation)
    :
#ifdef _WIN32
      OVERLAPPED{},
#endif
      owner(std::move(channel)), lifetime(std::move(counters)), offset(start),
      size(length), epoch(generation) {
#ifdef _WIN32
    Offset = static_cast<DWORD>(start);
    OffsetHigh = static_cast<DWORD>(start >> 32);
#endif
    ++lifetime->requests;
}

Request::~Request() { --lifetime->requests; }

// A versioned wakeup allows an idle transition to wake the background pool
// without acquiring its mutex, even between checking admission and sleeping.
struct Event {
    std::atomic<std::uint64_t> version{};
    void signal() {
        ++version;
        version.notify_all();
    }
};

struct Priority {
    std::atomic<std::size_t> demand{};
    Event background_event;
};

class Channel : public std::enable_shared_from_this<Channel> {
public:
    Channel(Lane lane, const std::filesystem::path* path, SimulatedDevice device,
            Options options, std::shared_ptr<Priority> priority)
        : foreground_(lane == Lane::Foreground), options_(options), device_(device),
          priority_(std::move(priority)),
          event_(foreground_ ? local_event_ : priority_->background_event) {
        const auto count = foreground_ ? options.foreground_workers : options.background_workers;
        if (path) {
            file_ = std::make_unique<NativeFile>(*path, lane, count);
        }
        workers_.reserve(count);
        try {
            for (std::size_t i = 0; i < count; ++i) {
                workers_.emplace_back([this] { run(); });
            }
        } catch (...) {
            stop();
            throw;
        }
    }

    ~Channel() { stop(); }

    void request_stop() {
        {
            std::lock_guard lock(mutex_);
            if (stopping_) {
                return;
            }
            stopping_ = true;
            while (!queue_.empty()) {
                cancel_locked(*queue_.front());
            }
            for (const auto& request : active_) {
                cancel_locked(*request);
            }
        }
        event_.signal();
    }

    void stop() {
        request_stop();
        for (auto& worker : workers_) {
            worker.join();
        }
        workers_.clear();
    }

    RequestPtr submit(std::uint64_t offset, std::size_t bytes, std::uint64_t epoch) {
        constexpr auto max_offset = std::numeric_limits<std::int64_t>::max();
        if (!bytes || bytes > std::numeric_limits<std::uint32_t>::max() ||
            offset > static_cast<std::uint64_t>(max_offset) - (bytes - 1) ||
            (!foreground_ && bytes > options_.max_bg_inflight_bytes)) {
            throw std::invalid_argument("invalid read range or oversized prefetch");
        }
        auto request = std::make_shared<Request>(weak_from_this(), lifetime_, offset, bytes, epoch);
        {
            std::lock_guard lock(mutex_);
            request->position = queue_.insert(queue_.end(), request);
            if (foreground_) {
                ++priority_->demand;
            } else if (epoch < watermark_) {
                cancel_locked(*request);
                return request;
            }
        }
        event_.signal();
        return request;
    }

    bool cancel(Request& request) {
        std::lock_guard lock(mutex_);
        return cancel_locked(request);
    }

    std::size_t cancel_before(std::uint64_t epoch) {
        std::lock_guard lock(mutex_);
        if (epoch <= watermark_) {
            return 0;
        }
        watermark_ = epoch;
        std::size_t count = 0;
        for (auto* list : {&queue_, &active_}) {
            for (auto it = list->begin(); it != list->end();) {
                auto& request = **it++;
                if (request.epoch < epoch && cancel_locked(request)) {
                    ++count;
                }
            }
        }
        return count;
    }

    LaneStats stats() const {
        std::lock_guard lock(mutex_);
        return {queue_.size(), active_.size(), bytes_, peak_requests_, peak_bytes_,
                lifetime_->requests.load(), lifetime_->buffers.load()};
    }

private:
    bool admits(std::size_t size) const {
        if (foreground_) {
            return true;
        }
        const bool busy = priority_->demand.load() != 0;
        const std::size_t divisor = busy ? 2 : 1;
        const auto limit = std::max<std::size_t>(1, options_.max_bg_inflight_bytes / divisor);
        const auto depth = std::max<std::size_t>(1, options_.max_bg_inflight_requests / divisor);
        return active_.size() < depth && size <= limit && bytes_ <= limit - size;
    }

    RequestPtr next() {
        for (;;) {
            std::unique_lock lock(mutex_);
            const auto observed = event_.version.load();
            if (stopping_) {
                return {};
            }
            if (!queue_.empty() && admits(queue_.front()->size)) {
                auto request = queue_.front();
                active_.splice(active_.end(), queue_, request->position);
                request->phase = Request::Phase::Active;
                bytes_ += request->size;
                peak_bytes_ = std::max(peak_bytes_, bytes_);
                peak_requests_ = std::max(peak_requests_, active_.size());
                return request;
            }
            lock.unlock();
            event_.version.wait(observed);
        }
    }

    bool cancel_locked(Request& request) {
        if (request.phase == Request::Phase::Done || request.cancelled.exchange(true)) {
            return false;
        }
        if (request.phase == Request::Phase::Queued) {
            finish_locked({&request, 0, {}});
        } else if (file_) {
            file_->cancel(request);
        } else {
            simulation_cv_.notify_all();
        }
        return true;
    }

    void finish_locked(Completion completion) {
        auto& request = *completion.request;
        auto keep_alive = std::move(*request.position);
        if (request.phase == Request::Phase::Active) {
            bytes_ -= request.size;
            active_.erase(request.position);
        } else {
            queue_.erase(request.position);
        }
        request.phase = Request::Phase::Done;
        if (request.cancelled.load()) {
            completion.error = std::make_error_code(std::errc::operation_canceled);
        }
        if (completion.error || !completion.bytes) {
            request.storage.reset();
            completion.bytes = 0;
        }
        request.result = {completion.error, completion.bytes, std::move(request.storage)};
        if (foreground_ && --priority_->demand == 0) {
            priority_->background_event.signal();
        }
        request.ready.store(true, std::memory_order_release);
        request.ready.notify_all();
        if (!foreground_) {
            event_.signal();
        }
    }

    Completion simulate(Request& request) {
        using namespace std::chrono;
        const auto base = foreground_ ? device_.foreground_latency : device_.background_latency;
        const auto cancelled = [&] { return request.cancelled.load(); };
        {
            std::unique_lock lock(mutex_);
            if (base == microseconds::max()) {
                simulation_cv_.wait(lock, cancelled);
            } else {
                constexpr std::int64_t mib = 1024 * 1024;
                const auto size = static_cast<std::int64_t>(request.size);
                const auto delay = base + device_.per_mib * (size / mib) +
                                   device_.per_mib * (size % mib) / mib;
                if (delay.count()) {
                    simulation_cv_.wait_for(lock, delay, cancelled);
                }
            }
        }
        auto* data = request.storage.get();
        std::size_t filled = 0;
        while (filled < request.size && !cancelled()) {
            const auto chunk = std::min<std::size_t>(request.size - filled, 64 * 1024);
            for (std::size_t i = 0; i < chunk; ++i) {
                data[filled + i] = static_cast<std::byte>((request.offset + filled + i) & 255);
            }
            filled += chunk;
        }
        return {&request, filled, {}};
    }

    Completion execute(RequestPtr request) {
        if (request->cancelled.load()) {
            return {request.get(), 0, {}};
        }
        try {
            auto* data = new std::byte[request->size];
            ++lifetime_->buffers;
            request->storage = std::shared_ptr<std::byte[]>(data, [counts = lifetime_](std::byte* p) {
                delete[] p;
                --counts->buffers;
            });
        } catch (const std::bad_alloc&) {
            return {request.get(), 0, std::make_error_code(std::errc::not_enough_memory)};
        }
        return file_ ? file_->read(std::move(request)) : simulate(*request);
    }

    void run() {
        while (auto request = next()) {
            // The active list keeps the operation alive through native completion.
            const auto completion = execute(std::move(request));
            std::lock_guard lock(mutex_);
            finish_locked(completion);
        }
    }

    const bool foreground_;
    const Options options_;
    const SimulatedDevice device_;
    const std::shared_ptr<Priority> priority_;
    const std::shared_ptr<Lifetime> lifetime_ = std::make_shared<Lifetime>();
    Event local_event_;
    Event& event_;
    std::unique_ptr<NativeFile> file_;
    mutable std::mutex mutex_;
    std::condition_variable simulation_cv_;
    Requests queue_;
    Requests active_;
    std::size_t bytes_{};
    std::size_t peak_bytes_{};
    std::size_t peak_requests_{};
    std::uint64_t watermark_{};
    bool stopping_{};
    std::vector<std::thread> workers_;
};

} // namespace dual_lane::detail

namespace dual_lane {

IoToken::IoToken(std::shared_ptr<detail::Request> request) : request_(std::move(request)) {}

IoResult IoToken::wait_one() const {
    request_->ready.wait(false, std::memory_order_acquire);
    return request_->result;
}

std::optional<IoResult> IoToken::try_poll() const {
    if (!request_->ready.load(std::memory_order_acquire)) {
        return std::nullopt;
    }
    return request_->result;
}

bool IoToken::cancel() const {
    if (auto owner = request_->owner.lock()) {
        return owner->cancel(*request_);
    }
    return false;
}

Scheduler::Scheduler(const std::filesystem::path& file, Options options)
    : Scheduler(&file, {}, options) {}

Scheduler::Scheduler(SimulatedDevice device, Options options)
    : Scheduler(nullptr, device, options) {}

Scheduler::Scheduler(const std::filesystem::path* path, SimulatedDevice device, Options options) {
    using namespace std::chrono;
    auto valid_latency = [](microseconds value) {
        return value == microseconds::max() || (value.count() >= 0 && value <= hours(24));
    };
    if (!options.foreground_workers || !options.background_workers ||
        !options.max_bg_inflight_bytes || !options.max_bg_inflight_requests ||
        !valid_latency(device.foreground_latency) || !valid_latency(device.background_latency) ||
        device.per_mib.count() < 0 || device.per_mib > hours(24)) {
        throw std::invalid_argument("invalid lane options or simulated latency");
    }
    auto priority = std::make_shared<detail::Priority>();
    foreground_ = std::make_shared<detail::Channel>(Lane::Foreground, path, device, options, priority);
    background_ = std::make_shared<detail::Channel>(Lane::Background, path, device, options, priority);
}

Scheduler::~Scheduler() {
    // Prevent the last demand cancellation from admitting more prefetches.
    // Signal both pools before joining a potentially blocking native reader.
    background_->request_stop();
    foreground_->stop();
    background_->stop();
}

detail::Channel& Scheduler::channel(Lane lane) const {
    return lane == Lane::Foreground ? *foreground_ : *background_;
}

IoToken Scheduler::read(Lane lane, std::uint64_t offset, std::size_t bytes, std::uint64_t epoch) {
    return IoToken(channel(lane).submit(offset, bytes, epoch));
}

std::size_t Scheduler::cancel_background_before(std::uint64_t epoch) {
    return background_->cancel_before(epoch);
}

LaneStats Scheduler::stats(Lane lane) const { return channel(lane).stats(); }

} // namespace dual_lane
