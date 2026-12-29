#include "internal.hpp"

#include <atomic>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>

namespace ckpt {

struct AsyncCheckpointSaver::Impl {
    static constexpr std::uint64_t stop = std::uint64_t{1} << 63;
    static constexpr std::uint64_t count_mask = stop - 1;

    const SaverOptions options;
    detail::Slot slots[2];
    std::mutex producers;
    std::mutex joining;
    std::atomic<std::uint64_t> published{0};
    std::atomic<std::uint64_t> completed{0};
    std::exception_ptr error;
    std::atomic<bool> failed{false};
    std::thread writer;

    explicit Impl(SaverOptions config)
        : options(std::move(config)), slots{detail::Slot(options), detail::Slot(options)} {
        std::filesystem::create_directories(options.directory);
        writer = std::thread([this] { run(); });
    }

    SubmitResult submit(Metadata metadata, std::span<const TensorView> tensors) noexcept {
        // The writer never takes this mutex. Concurrent trainers can retry or skip.
        std::unique_lock lock(producers, std::try_to_lock);
        if (!lock) return SubmitResult::busy;
        const auto next = published.load(std::memory_order_relaxed);
        if (next & stop) return SubmitResult::closed;
        if (failed.load(std::memory_order_acquire)) return SubmitResult::failed;
        if (next - completed.load(std::memory_order_acquire) == 2) return SubmitResult::busy;

        const auto result = slots[next % 2].stage(metadata, tensors);
        if (result == SubmitResult::accepted) {
            published.store(next + 1, std::memory_order_release);
            published.notify_one();
        }
        return result;
    }

    void run() noexcept {
        std::uint64_t done = 0;
        for (;;) {
            const auto value = published.load(std::memory_order_acquire);
            if ((value & count_mask) == done) {
                if (value & stop) return;
                published.wait(value, std::memory_order_relaxed);
                continue;
            }
            try {
                slots[done % 2].commit(options);
            } catch (...) {
                // Publish the first error once, but finish already accepted work.
                if (!error) {
                    error = std::current_exception();
                    failed.store(true, std::memory_order_release);
                }
            }
            // Release the slot only after all reads of this generation are over.
            completed.store(++done, std::memory_order_release);
            completed.notify_all();
        }
    }

    void check_error() const {
        if (failed.load(std::memory_order_acquire)) std::rethrow_exception(error);
    }

    void drain() const {
        const auto target = published.load(std::memory_order_acquire) & count_mask;
        auto done = completed.load(std::memory_order_acquire);
        while (done < target) {
            completed.wait(done, std::memory_order_relaxed);
            done = completed.load(std::memory_order_acquire);
        }
        check_error();
    }

    void shutdown() {
        std::lock_guard join_lock(joining);
        if (!writer.joinable()) return;
        {
            std::lock_guard lock(producers);
            // Change the wait value even if the queue is empty to avoid lost wakeups.
            published.fetch_or(stop, std::memory_order_release);
        }
        published.notify_one();
        writer.join();
    }
};

AsyncCheckpointSaver::AsyncCheckpointSaver(SaverOptions options)
    : impl_(std::make_unique<Impl>(std::move(options))) {}

AsyncCheckpointSaver::~AsyncCheckpointSaver() {
    impl_->shutdown();
}

SubmitResult AsyncCheckpointSaver::submit_snapshot(Metadata metadata,
                                                  std::span<const TensorView> tensors) noexcept {
    return impl_->submit(metadata, tensors);
}

void AsyncCheckpointSaver::flush() {
    impl_->drain();
}

void AsyncCheckpointSaver::close() {
    impl_->shutdown();
    impl_->check_error();
}

} // namespace ckpt
