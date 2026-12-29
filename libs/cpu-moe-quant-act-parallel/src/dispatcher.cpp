#include "moe_quant/dispatcher.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <type_traits>

#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace moe_quant {
namespace detail {

// Eight packed blocks occupy nine cache lines. Even a partial final chunk
// belongs entirely to one worker, and the next row starts on a fresh line.
struct alignas(64) BlockChunk {
    Block32 blocks[blocks_per_chunk];
};
static_assert(sizeof(BlockChunk) == blocks_per_chunk * sizeof(Block32));

} // namespace detail

std::span<const Block32> BatchView::chunk(std::size_t token, std::size_t index) const {
    if (token >= tokens_ || index >= chunks_per_row()) throw std::out_of_range("batch chunk");
    const auto count = std::min(blocks_per_chunk, blocks_per_row() - index * blocks_per_chunk);
    return {data_[token * chunks_per_row() + index].blocks, count};
}

const Block32& BatchView::block(std::size_t token, std::size_t index) const {
    if (index >= blocks_per_row()) throw std::out_of_range("batch block");
    return chunk(token, index / blocks_per_chunk)[index % blocks_per_chunk];
}

namespace {

constexpr std::size_t chunk_size = block_size * blocks_per_chunk;
constexpr std::size_t max_chunks = max_tokens * ((max_hidden + chunk_size - 1) / chunk_size);

enum class State : unsigned { idle, run, stop };

struct alignas(64) Worker {
    std::atomic<State> state{State::idle};
    std::thread thread;

    void publish(State value) noexcept {
        state.store(value, std::memory_order_release);
        state.notify_one();
    }

    // Adjacent batches often arrive before a worker needs to sleep.
    State wait_while(State previous) const noexcept {
#if defined(__SSE2__) || defined(_M_X64)
        for (unsigned i = 0; i < 128; ++i) {
            const auto next = state.load(std::memory_order_acquire);
            if (next != previous) return next;
            _mm_pause();
        }
#endif
        state.wait(previous, std::memory_order_acquire);
        return state.load(std::memory_order_acquire);
    }
};

struct alignas(64) Job {
    const void* input;
    std::size_t tokens;
    std::size_t hidden;
    std::size_t row_chunks;
    std::size_t workers;
    bool bf16;
};

} // namespace

struct ParallelQuantDispatcher::Impl {
    const detail::Kernels kernels;
    const std::size_t threads;
    std::unique_ptr<Worker[]> pool;
    std::mutex mutex;
    DispatchStats counters{};
    std::optional<CacheKey> cached;
    Job job{};
    std::array<detail::BlockChunk, max_chunks> output;

    Impl(std::size_t count, Backend backend)
        : kernels(detail::select_kernels(backend)), threads(count) {
        if (count == 0 || count > max_chunks) throw std::invalid_argument("invalid thread count");
        if (count == 1) return;
        pool = std::make_unique<Worker[]>(threads - 1);
        try {
            for (std::size_t i = 1; i < threads; ++i) {
                pool[i - 1].thread = std::thread([this, i] {
                    auto& worker = pool[i - 1];
                    while (worker.wait_while(State::idle) == State::run) {
                        run_slice(i);
                        worker.publish(State::idle);
                    }
                });
            }
        } catch (...) {
            stop_workers();
            throw;
        }
    }

    ~Impl() { stop_workers(); }

    void stop_workers() noexcept {
        for (std::size_t i = 0; i + 1 < threads; ++i) {
            auto& worker = pool[i];
            if (worker.thread.joinable()) {
                worker.publish(State::stop);
                worker.thread.join();
            }
        }
    }

    template<class T>
    void quantize_range(std::size_t begin, std::size_t end, detail::Kernel<T> kernel) noexcept {
        const auto* input = static_cast<const T*>(job.input);
        for (auto index = begin; index < end; ++index) {
            const auto token = index / job.row_chunks;
            const auto column = (index % job.row_chunks) * chunk_size;
            const auto* src = input + token * job.hidden + column;
            const auto count = std::min(chunk_size, job.hidden - column);
            for (std::size_t lane = 0; lane < count; lane += block_size) {
                kernel(src + lane, std::min(block_size, count - lane),
                       output[index].blocks[lane / block_size]);
            }
        }
    }

    void run_slice(std::size_t id) noexcept {
        const auto total = job.tokens * job.row_chunks;
        const auto begin = total * id / job.workers;
        const auto end = total * (id + 1) / job.workers;
        if (job.bf16) {
            quantize_range(begin, end, kernels.bf16);
        } else {
            quantize_range(begin, end, kernels.fp32);
        }
    }

    template<class T>
    BatchView dispatch(std::optional<CacheKey> key, std::span<const T> input,
                       std::size_t tokens, std::size_t hidden) {
        constexpr bool bf16 = std::is_same_v<T, BFloat16>;
        if (tokens == 0 || tokens > max_tokens || hidden < min_hidden || hidden > max_hidden
            || input.size() != tokens * hidden) {
            throw std::invalid_argument("invalid batch dimensions or input length");
        }

        std::lock_guard lock(mutex);
        const BatchView result(output.data(), tokens, hidden);
        if (key && key == cached && tokens == job.tokens && hidden == job.hidden
            && bf16 == job.bf16) {
            ++counters.cache_hits;
            counters.last_workers = 0;
            return result;
        }

        const auto chunks = result.chunks_per_row();
        const std::size_t team = tokens == 1 || tokens * hidden < parallel_threshold
            ? 1 : std::min(threads, tokens * chunks);
        job = {input.data(), tokens, hidden, chunks, team, bf16};

        // Each worker has a single producer and a single consumer in each
        // direction. The release/acquire handoffs publish the job and results.
        for (std::size_t i = 0; i + 1 < team; ++i) pool[i].publish(State::run);
        run_slice(0);
        for (std::size_t i = 0; i + 1 < team; ++i) pool[i].wait_while(State::run);

        job.input = nullptr;
        cached = key;
        ++counters.quantized_batches;
        counters.last_workers = team;
        return result;
    }
};

ParallelQuantDispatcher::ParallelQuantDispatcher(std::size_t threads, Backend backend)
    : impl_(std::make_unique<Impl>(threads, backend)) {}

ParallelQuantDispatcher::~ParallelQuantDispatcher() = default;

Backend ParallelQuantDispatcher::backend() const noexcept { return impl_->kernels.backend; }

DispatchStats ParallelQuantDispatcher::stats() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->counters;
}

void ParallelQuantDispatcher::invalidate_cache() {
    std::lock_guard lock(impl_->mutex);
    impl_->cached.reset();
}

BatchView ParallelQuantDispatcher::quantize(std::span<const float> input,
                                             std::size_t tokens, std::size_t hidden) {
    return impl_->dispatch(std::nullopt, input, tokens, hidden);
}

BatchView ParallelQuantDispatcher::quantize(std::span<const BFloat16> input,
                                             std::size_t tokens, std::size_t hidden) {
    return impl_->dispatch(std::nullopt, input, tokens, hidden);
}

BatchView ParallelQuantDispatcher::quantize_cached(CacheKey key, std::span<const float> input,
                                                    std::size_t tokens, std::size_t hidden) {
    return impl_->dispatch(key, input, tokens, hidden);
}

BatchView ParallelQuantDispatcher::quantize_cached(CacheKey key, std::span<const BFloat16> input,
                                                    std::size_t tokens, std::size_t hidden) {
    return impl_->dispatch(key, input, tokens, hidden);
}

} // namespace moe_quant
