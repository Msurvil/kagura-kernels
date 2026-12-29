#include "draft_promo/cpu_backend.hpp"

#include <atomic>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace draft_promo {

static_assert(std::atomic<std::uint64_t>::is_always_lock_free);

struct CpuBackend::Lane {
    std::vector<Job> queue;
    alignas(64) std::atomic<std::uint64_t> issued{0};
    alignas(64) std::atomic<std::uint64_t> done{0};
    std::atomic<bool> stopping{false};
    std::thread worker;

    explicit Lane(std::size_t capacity) : queue(capacity), worker([this] { run(); }) {}

    ~Lane() {
        wait_through(issued.load(std::memory_order_relaxed));
        stopping.store(true, std::memory_order_release);
        worker.join();
    }

    Fence submit(Stream stream, Job job) noexcept {
        const auto index = issued.load(std::memory_order_relaxed);
        // The consumer owns this cell until its callback has returned.
        if (!job.work.callback || index == std::numeric_limits<std::uint64_t>::max() ||
            index - done.load(std::memory_order_acquire) == queue.size()) {
            return {};
        }
        queue[index % queue.size()] = job;
        issued.store(index + 1, std::memory_order_release);
        return {stream, index + 1};
    }

    void run() noexcept {
        std::uint64_t index = 0;
        for (;;) {
            if (index != issued.load(std::memory_order_acquire)) {
                queue[index % queue.size()].execute();
                done.store(++index, std::memory_order_release);
            } else if (stopping.load(std::memory_order_acquire)) {
                return;
            } else {
                std::this_thread::yield();
            }
        }
    }

    void wait_through(std::uint64_t sequence) const noexcept {
        while (done.load(std::memory_order_acquire) < sequence) {
            std::this_thread::yield();
        }
    }
};

CpuBackend::CpuBackend(std::size_t capacity_per_stream) {
    if (capacity_per_stream == 0) {
        throw std::invalid_argument("stream capacity must be positive");
    }
    transfer_ = std::make_unique<Lane>(capacity_per_stream);
    compute_ = std::make_unique<Lane>(capacity_per_stream);
}

CpuBackend::~CpuBackend() = default;

Fence CpuBackend::try_submit(Stream stream, Job job) noexcept {
    return (stream == Stream::Transfer ? transfer_ : compute_)->submit(stream, job);
}

std::uint64_t CpuBackend::completed(Stream stream) const noexcept {
    return (stream == Stream::Transfer ? transfer_ : compute_)->done.load(std::memory_order_acquire);
}

bool CpuBackend::wait(Fence fence) noexcept {
    const auto& lane = fence.stream == Stream::Transfer ? transfer_ : compute_;
    if (!fence || fence.sequence > lane->issued.load(std::memory_order_acquire)) {
        return false;
    }
    lane->wait_through(fence.sequence);
    return true;
}

} // namespace draft_promo
