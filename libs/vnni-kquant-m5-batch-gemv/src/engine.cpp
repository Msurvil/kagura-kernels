#include "internal.hpp"
#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#ifdef KQUANT_X86
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#include <immintrin.h>
#endif
#endif

namespace kquant {
namespace {
#ifdef KQUANT_X86
struct CpuInfo { unsigned a, b, c, d; };

CpuInfo cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#ifdef _MSC_VER
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {unsigned(r[0]), unsigned(r[1]), unsigned(r[2]), unsigned(r[3])};
#else
    CpuInfo r{};
    __cpuid_count(leaf, subleaf, r.a, r.b, r.c, r.d);
    return r;
#endif
}

#ifndef _MSC_VER
__attribute__((target("xsave")))
#endif
bool ymm_enabled() noexcept { return (_xgetbv(0) & 6) == 6; }
#endif

Backend detect() noexcept {
#ifdef KQUANT_X86
    constexpr unsigned avx_and_osxsave = (1u << 28) | (1u << 27);
    if (cpuid(0).a < 7 || (cpuid(1).c & avx_and_osxsave) != avx_and_osxsave || !ymm_enabled())
        return Backend::scalar;
    const auto base = cpuid(7);
    if ((base.b & (1u << 5)) == 0) return Backend::scalar;
    if (base.a >= 1 && (cpuid(7, 1).a & (1u << 4))) return Backend::vnni;
    return Backend::avx2;
#else
    return Backend::scalar;
#endif
}

template<Weight W>
detail::Kernel resolve(Backend backend) {
    if (backend == Backend::automatic) backend = best_backend();
    if (!available(backend)) throw std::invalid_argument("Unsupported backend");
#ifdef KQUANT_X86
    if (backend == Backend::vnni) return detail::vnni<W>;
    if (backend == Backend::avx2) return detail::avx2<W>;
#endif
    return detail::scalar<W>;
}
} // namespace

Backend best_backend() noexcept {
    static const Backend detected = detect();
    return detected;
}

bool available(Backend backend) noexcept {
    switch (backend) {
    case Backend::automatic:
    case Backend::scalar: return true;
    case Backend::avx2: return best_backend() != Backend::scalar;
    case Backend::vnni: return best_backend() == Backend::vnni;
    default: return false;
    }
}

void detail::validate(Shape s, std::size_t weights, std::size_t input, std::size_t output,
                      std::size_t input_columns_per_element) {
    const auto matches = [](std::size_t size, std::size_t count, std::size_t width) {
        return size / width == count && size % width == 0;
    };
    if (!s.tokens || s.tokens > 8 || !s.columns || s.columns % 256 ||
        !matches(weights, s.rows, s.columns / 256) ||
        !matches(input, s.tokens, s.columns / input_columns_per_element) ||
        !matches(output, s.rows, s.tokens))
        throw std::invalid_argument("Invalid shape or span length");
}

class Engine::Pool {
    std::mutex mutex_;
    std::condition_variable start_, done_;
    std::vector<std::thread> workers_;
    std::size_t epoch_ = 0, pending_ = 0;
    bool closing_ = false;
    detail::Kernel kernel_ = nullptr;
    detail::Job job_{};

    // A worker owns whole row pairs. Only the last pair can be incomplete.
    void run(std::size_t id) const noexcept {
        const auto rows = job_.shape.rows;
        const auto pairs = (rows + 1) / 2;
        const auto count = workers_.size() + 1;
        const auto boundary = [=](std::size_t i) {
            return std::min(rows, 2 * ((pairs / count) * i + std::min(i, pairs % count)));
        };
        const auto begin = boundary(id), end = boundary(id + 1);
        if (begin != end) kernel_(job_, begin, end);
    }

    void worker(std::size_t id) {
        std::size_t seen = 0;
        std::unique_lock lock(mutex_);
        for (;;) {
            start_.wait(lock, [&] { return closing_ || epoch_ != seen; });
            if (closing_) return;
            seen = epoch_;
            lock.unlock();
            run(id);
            lock.lock();
            if (--pending_ == 0) done_.notify_one();
        }
    }

    void close() {
        {
            std::lock_guard lock(mutex_);
            closing_ = true;
        }
        start_.notify_all();
        for (auto& worker : workers_) worker.join();
    }

public:
    explicit Pool(std::size_t threads) {
        workers_.reserve(threads - 1);
        try {
            for (std::size_t i = 1; i < threads; ++i)
                workers_.emplace_back(&Pool::worker, this, i);
        } catch (...) {
            close();
            throw;
        }
    }
    ~Pool() { close(); }

    void execute(detail::Kernel kernel, const detail::Job& job) {
        std::unique_lock lock(mutex_);
        job_ = job;
        kernel_ = kernel;
        pending_ = workers_.size();
        ++epoch_;
        lock.unlock();
        start_.notify_all();
        run(0);
        lock.lock();
        done_.wait(lock, [&] { return pending_ == 0; });
    }
};

Engine::Engine(std::size_t threads) {
    if (!threads) throw std::invalid_argument("Expected at least one thread");
    if (threads > 1) pool_ = std::make_unique<Pool>(threads);
}
Engine::~Engine() = default;

template<Weight W>
void Engine::gemv(Shape s, std::span<const W> w, std::span<const Q8_1> x, std::span<float> y,
                  Backend backend) {
    detail::validate(s, w.size(), x.size(), y.size(), 32);
    const auto kernel = resolve<W>(backend);
    if (s.rows == 0) return;
    const detail::Job job{s, w.data(), x.data(), y.data()};
    if (!pool_ || s.rows <= 2) kernel(job, 0, s.rows);
    else pool_->execute(kernel, job);
}

#define KQUANT_INSTANTIATE(W) \
    template void Engine::gemv<W>(Shape, std::span<const W>, std::span<const Q8_1>, std::span<float>, Backend)
KQUANT_INSTANTIATE(SB4);
KQUANT_INSTANTIATE(SB5);
KQUANT_INSTANTIATE(SB6);
#undef KQUANT_INSTANTIATE

} // namespace kquant
