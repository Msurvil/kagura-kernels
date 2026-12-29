// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

namespace lmhead {
namespace {
Backend select_backend(Backend requested) {
    if (!available(requested)) throw std::invalid_argument("unsupported LM head backend");
    if (requested != Backend::automatic) return requested;
    if (available(Backend::avx_vnni)) return Backend::avx_vnni;
    return available(Backend::avx2) ? Backend::avx2 : Backend::scalar;
}
} // namespace

struct Projector::Impl {
    const Backend backend;
    const std::size_t count;
    std::vector<std::array<detail::Partial, max_batch>> scratch;
    std::vector<std::thread> workers;
    std::array<float, max_batch * blocks_per_row> state_scales;

    std::mutex calls;
    std::mutex gate;
    std::condition_variable ready, done;
    bool stopping = false;
    std::size_t generation = 0;
    std::size_t pending = 0;
    detail::Inputs job{};
    detail::Kernel* kernel = nullptr;

    Impl(std::size_t n, Backend requested) : backend(select_backend(requested)), count(n) {
        if (n == 0 || n > max_threads) throw std::invalid_argument("expected 1 to 256 threads");
        scratch.resize(n);
        workers.reserve(n - 1);
        try {
            for (std::size_t i = 1; i < n; ++i) workers.emplace_back([this, i] { worker(i); });
        } catch (...) {
            stop();
            throw;
        }
    }

    ~Impl() { stop(); }

    void stop() {
        {
            std::lock_guard lock(gate);
            stopping = true;
        }
        ready.notify_all();
        for (auto& w : workers) w.join();
    }

    void compute(std::size_t i) noexcept {
        auto* p = scratch[i].data();
        for (std::size_t m = 0; m < job.batch; ++m) p[m].reset();
        kernel(job, i * job.vocab / count, (i + 1) * job.vocab / count, p);
    }

    void worker(std::size_t i) {
        std::size_t seen = 0;
        std::unique_lock lock(gate);
        for (;;) {
            ready.wait(lock, [&] { return stopping || seen != generation; });
            if (stopping) return;
            seen = generation;
            lock.unlock();
            compute(i);
            lock.lock();
            if (--pending == 0) done.notify_one();
        }
    }

    Status run(detail::Inputs in, std::span<Result> output) {
        std::lock_guard serial(calls);
        if (in.packed_states) {
            for (std::size_t i = 0; i < in.batch * blocks_per_row; ++i)
                state_scales[i] = decode_scale(in.packed_states[i].scale);
            in.state_scales = state_scales.data();
        }
        // Publication and completion both synchronize through gate. All workers
        // finish reading the job before it can be replaced by the next call.
        {
            std::lock_guard lock(gate);
            job = in;
            kernel = backend == Backend::scalar ? detail::scalar :
                     backend == Backend::avx_vnni && in.packed_states ? detail::vnni :
                     detail::avx2;
            pending = workers.size();
            ++generation;
        }
        ready.notify_all();
        compute(0);
        if (!workers.empty()) {
            std::unique_lock lock(gate);
            done.wait(lock, [&] { return pending == 0; });
        }
        for (const auto& rows : scratch)
            for (std::size_t m = 0; m < in.batch; ++m)
                if (!rows[m].valid) return Status::non_finite;
        for (std::size_t m = 0; m < in.batch; ++m) {
            detail::Partial merged;
            merged.reset();
            for (const auto& rows : scratch) merged.merge(rows[m]);
            merged.finish(output[m]);
        }
        return Status::ok;
    }

    template<class W, class X>
    Status project(std::span<const W> weights, std::span<const X> states, std::span<Result> out) {
        constexpr auto width = std::is_same_v<W, Q8_0> ? blocks_per_row : hidden_size;
        constexpr auto stride = std::is_same_v<X, Q8_0> ? blocks_per_row : hidden_size;
        const auto v = weights.size() / width;
        if (v < top_k || v > max_vocab || weights.size() % width ||
            out.empty() || out.size() > max_batch || states.size() != out.size() * stride)
            return Status::invalid_shape;
        detail::Inputs in{nullptr, nullptr, nullptr, nullptr, out.size(), v, nullptr};
        if constexpr (std::is_same_v<W, Q8_0>) in.quantized = weights.data();
        else in.bfloat = weights.data();
        if constexpr (std::is_same_v<X, Q8_0>) in.packed_states = states.data();
        else in.states = states.data();
        return run(in, out);
    }
};

Projector::Projector(std::size_t n, Backend b) : impl_(std::make_unique<Impl>(n, b)) {}
Projector::~Projector() = default;
Backend Projector::backend() const noexcept { return impl_->backend; }
std::size_t Projector::threads() const noexcept { return impl_->count; }

Status Projector::project(std::span<const Q8_0> w, std::span<const float> x, std::span<Result> y) {
    return impl_->project(w, x, y);
}
Status Projector::project(std::span<const BF16> w, std::span<const float> x, std::span<Result> y) {
    return impl_->project(w, x, y);
}
Status Projector::project(std::span<const Q8_0> w, std::span<const Q8_0> x, std::span<Result> y) {
    return impl_->project(w, x, y);
}
} // namespace lmhead
