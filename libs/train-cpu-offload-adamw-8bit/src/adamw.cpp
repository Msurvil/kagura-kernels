#include "internal.hpp"

#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>
#if defined(ADAMW8_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace adamw8 {

bool avx2_available() noexcept {
#if !defined(ADAMW8_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int flags = (1 << 12) | (1 << 27) | (1 << 28);
    if ((regs[2] & flags) != flags || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

namespace {

Options validate(Options o) {
    if (!(o.beta1 >= 0 && o.beta1 < 1 && o.beta2 >= 0 && o.beta2 < 1 &&
          o.eps > 0 && std::isfinite(o.eps) &&
          o.learning_rate >= 0 && std::isfinite(o.learning_rate) &&
          o.weight_decay >= 0 && std::isfinite(o.weight_decay) &&
          std::isfinite(o.learning_rate * o.weight_decay) &&
          o.max_grad_norm >= 0 && std::isfinite(o.max_grad_norm)))
        throw std::invalid_argument("Invalid AdamW hyperparameters");
    return o;
}

detail::Kernel select_kernel(const Config& config) {
    validate(config.adam);
    if (!config.threads) throw std::invalid_argument("Thread count must be positive");
    if (config.rounding != Rounding::nearest_even && config.rounding != Rounding::stochastic)
        throw std::invalid_argument("Invalid rounding mode");
    if (config.backend == Backend::scalar) return detail::scalar_block;
    if (config.backend != Backend::automatic && config.backend != Backend::avx2)
        throw std::invalid_argument("Invalid backend");
#ifdef ADAMW8_HAS_AVX2
    if (avx2_available()) return detail::avx2_block;
#endif
    if (config.backend == Backend::avx2)
        throw std::runtime_error("AVX2 with FMA is unavailable");
    return detail::scalar_block;
}

detail::Parameters prepare(Options o, std::uint64_t step, std::span<const float> g) {
    float clip = 1;
    if (o.max_grad_norm > 0) {
        // Fixed index order makes clipping independent of worker count.
        double squared = 0;
        for (const float x : g) squared += static_cast<double>(x) * x;
        const double norm = std::sqrt(squared);
        if (norm > o.max_grad_norm) clip = static_cast<float>(o.max_grad_norm / norm);
    }
    const auto correction = [step](float beta) {
        return static_cast<float>(1.0 / (1.0 - std::pow(double(beta), double(step))));
    };
    return {o.beta1, o.beta2, 1 - o.beta1, 1 - o.beta2, correction(o.beta1), correction(o.beta2),
            o.learning_rate, -o.learning_rate * o.weight_decay, o.eps, clip};
}

// Index the rounding stream by logical step and tensor coordinate, never by worker.
std::uint16_t random_offset(std::uint64_t seed, std::uint64_t step, std::size_t index) noexcept {
    auto x = seed + 0x9e3779b97f4a7c15ULL * step + index;
    x ^= x >> 31;
    x *= 0xd6e8feb86659fd93ULL;
    x ^= x >> 27;
    x *= 0xa24baed4963ee407ULL;
    return static_cast<std::uint16_t>(x >> 48);
}

void check_sizes(std::size_t n, std::size_t w, std::size_t g) {
    if (n != w || n != g) throw std::invalid_argument("Weight or gradient size mismatch");
}

} // namespace

AdamW32::AdamW32(std::size_t count, Options options)
    : options_(validate(options)), m_(count), v_(count) {}

void AdamW32::step(std::span<float> w, std::span<const float> g) {
    check_sizes(m_.size(), w.size(), g.size());
    if (w.empty()) return;
    const auto p = prepare(options_, ++steps_, g);
    for (std::size_t i = 0; i < w.size(); ++i)
        detail::update(w[i], m_[i], v_[i], g[i], p);
}

struct AdamW8::Impl {
    Config config;
    detail::Kernel kernel;
    Moments state;
    std::size_t threads;
    std::uint64_t steps = 0;

    struct Job {
        float* fp;
        BFloat16* bf;
        const float* gradients;
        detail::Parameters params;
    };

    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable ready, done;
    const Job* current = nullptr;
    std::uint64_t generation = 0;
    std::size_t pending = 0;
    bool stopping = false;

    Impl(std::size_t count, Config c)
        : config(c), kernel(select_kernel(c)), state(count, c.block_size, c.mapping),
          threads(std::max<std::size_t>(1, std::min(c.threads, state.blocks()))) {
        workers.reserve(threads - 1);
        try {
            for (std::size_t i = 1; i < threads; ++i) workers.emplace_back([this, i] { worker(i); });
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ~Impl() { shutdown(); }

    void shutdown() {
        {
            std::lock_guard guard(mutex);
            stopping = true;
        }
        ready.notify_all();
        for (auto& thread : workers) thread.join();
    }

    void worker(std::size_t id) {
        std::uint64_t seen = 0;
        std::unique_lock lock(mutex);
        for (;;) {
            ready.wait(lock, [&] { return stopping || generation != seen; });
            if (stopping) return;
            seen = generation;
            const Job* job = current;
            lock.unlock();
            execute(id, *job);
            lock.lock();
            if (--pending == 0) done.notify_one();
        }
    }

    void execute(std::size_t id, const Job& job) noexcept {
        const auto length = state.blocks() / threads;
        const auto extra = state.blocks() % threads;
        const auto first = length * id + std::min(id, extra);
        const auto last = first + length + (id < extra);
        for (auto b = first; b < last; ++b) {
            const detail::Layout layout(state.size(), config.block_size, b);
            detail::Block block{state.m_.data() + layout.offset, state.v_.data() + layout.offset,
                                layout, config.mapping};
            const auto start = b * config.block_size;
            block.noise = std::uint32_t(steps) * detail::step_stride +
                          std::uint32_t(start) * detail::index_stride;
            if (job.fp) {
                kernel(block, job.fp + start, job.gradients + start, job.params);
            } else {
                alignas(32) float weights[detail::max_block];
                for (std::size_t i = 0; i < layout.count; ++i)
                    weights[i] = job.bf[start + i].value();
                kernel(block, weights, job.gradients + start, job.params);
                for (std::size_t i = 0; i < layout.count; ++i) {
                    job.bf[start + i] = config.rounding == Rounding::nearest_even
                        ? BFloat16::from_float(weights[i])
                        : BFloat16::round(weights[i], random_offset(config.seed, steps, start + i));
                }
            }
        }
    }

    void step(float* fp, BFloat16* bf, std::size_t n, std::span<const float> g) {
        check_sizes(state.size(), n, g.size());
        if (n == 0) return;
        const Job job{fp, bf, g.data(), prepare(config.adam, ++steps, g)};
        if (threads == 1) return execute(0, job);
        {
            std::lock_guard guard(mutex);
            current = &job;
            pending = threads - 1;
            ++generation;
        }
        ready.notify_all();
        execute(0, job);
        std::unique_lock lock(mutex);
        done.wait(lock, [&] { return pending == 0; });
        current = nullptr;
    }
};

AdamW8::AdamW8(std::size_t count, Config c) : impl_(std::make_unique<Impl>(count, c)) {}
AdamW8::~AdamW8() = default;

void AdamW8::step(std::span<float> w, std::span<const float> g) {
    impl_->step(w.data(), nullptr, w.size(), g);
}

void AdamW8::step(std::span<BFloat16> w, std::span<const float> g) {
    impl_->step(nullptr, w.data(), w.size(), g);
}

const Moments& AdamW8::moments() const noexcept { return impl_->state; }
std::uint64_t AdamW8::steps() const noexcept { return impl_->steps; }
Backend AdamW8::backend() const noexcept {
    return impl_->kernel == detail::scalar_block ? Backend::scalar : Backend::avx2;
}
std::size_t AdamW8::threads() const noexcept { return impl_->threads; }

} // namespace adamw8
