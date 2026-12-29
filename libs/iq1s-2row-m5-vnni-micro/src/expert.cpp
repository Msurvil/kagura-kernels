// SPDX-License-Identifier: MIT
#include "internal.hpp"
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace iq1s {
struct Executor::Impl {
    const std::size_t count;
    std::vector<std::thread> workers;
    std::mutex lock;
    std::condition_variable ready, done;
    std::size_t generation = 0, pending = 0, tiles = 0;
    bool stopping = false;
    Task task = nullptr;
    void* context = nullptr;

    explicit Impl(std::size_t n) : count(n) {
        if (!n) throw std::invalid_argument("num_threads must be positive");
        workers.reserve(n - 1);
        try {
            for (std::size_t i = 1; i < n; ++i)
                workers.emplace_back([this, i] { worker(i); });
        } catch (...) {
            stop();
            throw;
        }
    }
    ~Impl() { stop(); }

    void stop() noexcept {
        {
            std::lock_guard guard(lock);
            stopping = true;
        }
        ready.notify_all();
        for (auto& thread : workers) thread.join();
    }
    void execute(std::size_t id) const noexcept {
        const auto width = tiles / count;
        const auto extra = tiles % count;
        const auto first = width * id + std::min(id, extra);
        const auto last = first + width + (id < extra);
        if (first != last) task(context, first, last);
    }
    void worker(std::size_t id) noexcept {
        std::size_t seen = 0;
        std::unique_lock guard(lock);
        for (;;) {
            ready.wait(guard, [&] { return stopping || generation != seen; });
            if (stopping) return;
            seen = generation;
            guard.unlock();
            execute(id);
            guard.lock();
            if (--pending == 0) done.notify_one();
        }
    }
};

Executor::Executor(std::size_t n) : impl_(std::make_unique<Impl>(n)) {}
Executor::~Executor() = default;
std::size_t Executor::num_threads() const noexcept { return impl_->count; }
void Executor::run(std::size_t tiles, Task task, void* context) noexcept {
    auto& p = *impl_;
    if (tiles <= 1 || p.count == 1) {
        if (tiles) task(context, 0, tiles);
        return;
    }
    {
        std::lock_guard guard(p.lock);
        p.tiles = tiles;
        p.task = task;
        p.context = context;
        p.pending = p.workers.size();
        ++p.generation;
    }
    p.ready.notify_all();
    p.execute(0);
    std::unique_lock guard(p.lock);
    p.done.wait(guard, [&] { return p.pending == 0; });
}

namespace {
bool valid(MatrixView w) noexcept {
    return w.cols && w.rows && w.blocks.size() / blocks_for(w.cols) >= w.rows;
}
struct Job {
    MatrixView w;
    const Q8_K* x;
    std::size_t m;
    float* y;
    detail::Kernels kernels;

    template<bool Fused, bool Two>
    static void process(void* ptr, std::size_t first, std::size_t last) noexcept {
        const auto& job = *static_cast<const Job*>(ptr);
        const auto stride = blocks_for(job.w.cols);
        const auto rows = job.w.rows;
        constexpr auto step = (Fused || Two) ? 2u : 1u;
        for (auto r = first * step; r < last * step; r += step) {
            const auto* a = job.w.blocks.data() + r * stride;
            float ya[8], yb[8];
            if (Two && r + 1 < rows) {
                job.kernels.two(a, a + stride, job.x, stride, ya, yb);
            } else {
                job.kernels.one(a, nullptr, job.x, stride, ya, nullptr);
                if constexpr (Fused)
                    job.kernels.one(a + stride, nullptr, job.x, stride, yb, nullptr);
            }
            for (std::size_t t = 0; t < job.m; ++t) {
                if constexpr (Fused) {
                    const float gate = ya[t] / (1.0f + std::exp(-ya[t]));
                    job.y[t * (rows/2) + r/2] = gate * yb[t];
                } else {
                    job.y[t * rows + r] = ya[t];
                    if (Two && r + 1 < rows) job.y[t * rows + r + 1] = yb[t];
                }
            }
        }
    }
    template<bool Fused>
    void run(Rows mode, Executor* executor) noexcept {
        const bool two = mode == Rows::two;
        const auto count = (Fused || two) ? (w.rows+1)/2 : w.rows;
        const auto task = two ? process<Fused,true> : process<Fused,false>;
        if (executor) executor->run(count, task, this);
        else task(this, 0, count);
    }
};

bool gemv(MatrixView w, std::span<const Q8_K> x, std::size_t m, std::span<float> out,
          Rows rows, Backend backend, Executor* executor) noexcept {
    const auto kernels = detail::select(backend, m);
    if (!kernels.one || !valid(w) || x.size()/m < blocks_for(w.cols) || out.size()/m < w.rows)
        return false;
    Job{w, x.data(), m, out.data(), kernels}.run<false>(rows, executor);
    return true;
}
bool quantize_tokens(std::span<const float> input, std::size_t cols, std::size_t m,
                     std::span<Q8_K> q) noexcept {
    const auto stride = blocks_for(cols);
    for (std::size_t t = 0; t < m; ++t)
        if (!quantize(input.subspan(t*cols, cols), q.subspan(t*stride, stride))) return false;
    return true;
}
} // namespace

bool gemv_1row(MatrixView w, std::span<const Q8_K> x, std::size_t m,
               std::span<float> out, Backend backend, Executor* executor) noexcept {
    return gemv(w, x, m, out, Rows::one, backend, executor);
}
bool gemv_2row(MatrixView w, std::span<const Q8_K> x, std::size_t m,
               std::span<float> out, Backend backend, Executor* executor) noexcept {
    return gemv(w, x, m, out, Rows::two, backend, executor);
}
bool forward(ExpertView expert, std::span<const float> input, std::size_t m,
             Scratch scratch, std::span<float> out, Rows rows, Backend backend,
             Executor* executor) noexcept {
    const auto kernels = detail::select(backend, m);
    const auto h = expert.w2.rows, i = expert.w2.cols;
    if (!kernels.one || !valid(expert.w13) || !valid(expert.w2) ||
        expert.w13.cols != h || expert.w13.rows % 2 || expert.w13.rows/2 != i ||
        (rows != Rows::one && rows != Rows::two) ||
        input.size()/m < h || out.size()/m < h || scratch.hidden.size()/m < i ||
        scratch.quantized.size()/m < blocks_for(std::max(h, i))) return false;
    auto q = scratch.quantized;
    if (!quantize_tokens(input, h, m, q)) return false;
    Job{expert.w13, q.data(), m, scratch.hidden.data(), kernels}.run<true>(rows, executor);
    if (!quantize_tokens(scratch.hidden, i, m, q)) return false;
    Job{expert.w2, q.data(), m, out.data(), kernels}.run<false>(rows, executor);
    return true;
}
} // namespace iq1s
