#include "kernel.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace vnni_iq {
namespace {

Backend select_backend(Backend requested) {
    if (!supported(requested)) throw std::invalid_argument("unavailable backend");
    if (requested != Backend::automatic) return requested;
    if (supported(Backend::avx_vnni)) return Backend::avx_vnni;
    if (supported(Backend::avx2)) return Backend::avx2;
    return Backend::scalar;
}

detail::Kernels kernels_for(Backend backend) noexcept {
#if defined(VNNI_IQ_X86)
    if (backend == Backend::avx_vnni) return detail::avx_vnni;
    if (backend == Backend::avx2) return detail::avx2;
#else
    (void)backend;
#endif
    return detail::scalar;
}

struct Batch {
    std::span<const Expert> experts;
    std::span<const Q8K> x;
    std::size_t tile_rows;
    detail::Kernels kernels;
    std::size_t tiles = 0;
    alignas(64) std::atomic<std::size_t> next{0};

    std::size_t count(const Expert& expert) const noexcept {
        const auto rows = expert.output.size();
        return rows / tile_rows + (rows % tile_rows != 0);
    }

    Status validate(std::size_t threads) noexcept {
        constexpr auto limit = std::numeric_limits<std::size_t>::max();
        for (const auto& e : experts) {
            const auto bytes = block_bytes(e.format);
            if (!bytes) return Status::invalid_format;
            if (e.output.empty()) continue;
            if (x.size() > limit / bytes) return Status::size_overflow;
            const auto width = x.size() * bytes;
            const auto stride = e.row_stride_bytes ? e.row_stride_bytes : width;
            if (stride < width) return Status::invalid_stride;
            if (width) {
                const auto last = e.output.size() - 1;
                if (last > (limit - width) / stride) return Status::size_overflow;
                if (last * stride + width > e.weights.size()) return Status::short_weights;
            }
            // Allow a final unsuccessful fetch from every participant.
            if (count(e) > limit - threads - tiles) return Status::size_overflow;
            tiles += count(e);
        }
        return Status::ok;
    }

    void process() noexcept {
        // Tile numbers increase monotonically for each worker. A local cursor
        // maps them to ragged experts without an allocated work list.
        std::size_t index = 0;
        std::size_t base = 0;
        for (;;) {
            const auto tile = next.fetch_add(1, std::memory_order_relaxed);
            if (tile >= tiles) return;
            while (tile - base >= count(experts[index])) {
                base += count(experts[index]);
                ++index;
            }
            const auto& e = experts[index];
            const auto first = (tile - base) * tile_rows;
            auto out = e.output.subspan(first, std::min(tile_rows, e.output.size() - first));
            if (x.empty()) {
                std::fill(out.begin(), out.end(), 0.0f);
                continue;
            }
            const auto stride = e.row_stride_bytes ? e.row_stride_bytes
                                                   : x.size() * block_bytes(e.format);
            const auto dot = e.format == Format::iq2_xxs ? kernels.iq2 : kernels.iq1;
            for (std::size_t i = 0; i < out.size(); ++i)
                out[i] = dot(e.weights.data() + (first + i) * stride, x);
        }
    }
};

} // namespace

struct Dispatcher::Impl {
    const Backend backend;
    const detail::Kernels kernels;
    const std::size_t tile_rows;
    std::mutex submit;
    std::mutex state;
    std::condition_variable start;
    std::condition_variable finished;
    std::vector<std::thread> workers;
    Batch* batch = nullptr;
    std::size_t remaining = 0;
    bool generation = false;
    bool stopping = false;

    Impl(std::size_t threads, std::size_t rows, Backend requested)
        : backend(select_backend(requested)), kernels(kernels_for(backend)), tile_rows(rows) {
        if (!threads || !rows) throw std::invalid_argument("zero threads or tile size");
        workers.reserve(threads - 1);
        try {
            for (std::size_t i = 1; i < threads; ++i)
                workers.emplace_back([this] { worker(); });
        } catch (...) {
            stop();
            throw;
        }
    }

    ~Impl() { stop(); }

    void stop() {
        {
            std::lock_guard lock(state);
            stopping = true;
        }
        start.notify_all();
        for (auto& thread : workers) thread.join();
    }

    void worker() {
        bool seen = false;
        std::unique_lock lock(state);
        for (;;) {
            start.wait(lock, [&] { return stopping || generation != seen; });
            if (stopping) return;
            seen = generation;
            auto* job = batch;
            lock.unlock();
            job->process();
            lock.lock();
            if (--remaining == 0) finished.notify_one();
        }
    }

    void execute(Batch& job) {
        if (!job.tiles) return;
        if (workers.empty() || job.tiles == 1) {
            job.process();
            return;
        }
        // Publish one batch, regardless of the number or order of formats.
        std::unique_lock lock(state);
        batch = &job;
        remaining = workers.size();
        generation = !generation;
        lock.unlock();
        start.notify_all();
        job.process();
        lock.lock();
        finished.wait(lock, [&] { return remaining == 0; });
        batch = nullptr;
    }
};

Dispatcher::Dispatcher(std::size_t threads, std::size_t tile_rows, Backend backend)
    : impl_(std::make_unique<Impl>(threads, tile_rows, backend)) {}

Dispatcher::~Dispatcher() = default;

Backend Dispatcher::backend() const noexcept { return impl_->backend; }
std::size_t Dispatcher::threads() const noexcept { return impl_->workers.size() + 1; }

Status Dispatcher::run(std::span<const Expert> experts, std::span<const Q8K> x) {
    std::lock_guard lock(impl_->submit);
    Batch job{experts, x, impl_->tile_rows, impl_->kernels};
    const auto result = job.validate(threads());
    if (result == Status::ok) impl_->execute(job);
    return result;
}

} // namespace vnni_iq
