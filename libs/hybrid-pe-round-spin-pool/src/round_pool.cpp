// SPDX-License-Identifier: MIT
#include "hybrid/round_pool.hpp"

#include <algorithm>
#include <atomic>
#include <exception>
#include <limits>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
#define HYBRID_X86 1
#include <immintrin.h>
#if !defined(_MSC_VER)
#include <cpuid.h>
#endif
#endif

namespace hybrid {

bool pin_current_thread(int cpu) noexcept {
    if (cpu < 0) {
        return false;
    }
#if defined(_WIN32)
    if (static_cast<unsigned>(cpu) >= sizeof(DWORD_PTR) * 8) {
        return false;
    }
    return SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << cpu) != 0;
#elif defined(__linux__)
    if (cpu >= CPU_SETSIZE) {
        return false;
    }
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(static_cast<unsigned>(cpu), &mask);
    return pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask) == 0;
#else
    return false;
#endif
}

namespace {

using Word = std::uint32_t;
constexpr std::size_t cache_line = 64;
static_assert(std::atomic<Word>::is_always_lock_free);
static_assert(std::atomic<std::size_t>::is_always_lock_free);

inline void relax_cpu() noexcept {
#if defined(HYBRID_X86)
    _mm_pause();
#elif defined(_M_ARM64) || defined(_M_ARM)
    __yield();
#elif defined(__aarch64__)
    __asm__ volatile("yield");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

#if defined(HYBRID_X86) && (!defined(_MSC_VER) || _MSC_VER >= 1928)
bool has_waitpkg() noexcept {
#if defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuidex(regs, 7, 0);
    return (regs[2] & (1 << 5)) != 0;
#else
    unsigned a, b, c, d;
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) && (c & (1u << 5)) != 0;
#endif
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("waitpkg")))
#endif
void timed_pause() noexcept {
    // Bound the delay in TSC ticks, without requiring a global -mwaitpkg flag.
    (void)_tpause(0, __rdtsc() + 512);
}
#else
bool has_waitpkg() noexcept { return false; }
void timed_pause() noexcept {}
#endif

// floor(count * prefix / total), including counts near SIZE_MAX. Both weight
// operands are 32-bit, so only the product of the remainder needs widening.
std::size_t boundary(std::size_t count, Word prefix, Word total) noexcept {
    return count / total * prefix +
           static_cast<std::size_t>(std::uint64_t{count % total} * prefix / total);
}

enum Command : Word { park, wake, run_once, run_in_round, stop };
constexpr Word command_mask = 7;

struct alignas(cache_line) Participant {
    std::atomic<Word> completed{std::numeric_limits<Word>::max()};
    std::atomic<bool> parked{true};
    bool pinned = false;
    Word weight_begin = 0;
    Word weight_end = 0;
    std::exception_ptr error;
};

}  // namespace

struct RoundPool::Impl {
    using Clock = std::chrono::steady_clock;

    Impl(std::size_t count, const PoolOptions& options)
        : workers(count), watchdog(options.watchdog),
          waitpkg(options.enable_waitpkg && has_waitpkg()) {
        if (workers >= std::numeric_limits<Word>::max() ||
            (!options.workers.empty() && options.workers.size() != workers)) {
            throw std::invalid_argument("invalid worker count or topology size");
        }
        if (!options.p_weight || !options.e_weight || watchdog.count() <= 0) {
            throw std::invalid_argument("weights and watchdog must be positive");
        }
        participants = std::make_unique<Participant[]>(workers + 1);
        for (std::size_t id = 0; id <= workers; ++id) {
            const auto core = id == workers ? options.caller_core : config(options, id).core;
            const auto weight = core == CoreKind::performance ? options.p_weight : options.e_weight;
            if (weight > std::numeric_limits<Word>::max() - total_weight) {
                throw std::invalid_argument("combined core weight exceeds 32 bits");
            }
            participants[id].weight_begin = total_weight;
            total_weight += weight;
            participants[id].weight_end = total_weight;
        }

        threads.reserve(workers);
        try {
            for (std::size_t id = 0; id < workers; ++id) {
                threads.emplace_back(&Impl::worker_loop, this, id, config(options, id).cpu);
            }
        } catch (...) {
            shutdown();
            throw;
        }
        join_generation(0);
    }

    ~Impl() { shutdown(); }

    static WorkerConfig config(const PoolOptions& options, std::size_t id) noexcept {
        return options.workers.empty() ? WorkerConfig{} : options.workers[id];
    }

    void shutdown() noexcept {
        publish(stop);
        for (auto& thread : threads) {
            thread.join();
        }
    }

    // Only the coordinator publishes. The low bits carry the operation. Every
    // worker acknowledges each generation before reuse, even across wraparound.
    Word publish(Command command) noexcept {
        generation += command_mask + 1;
        const Word token = generation | command;
        signal.store(token, std::memory_order_release);
        // A worker can cross the watchdog boundary at any time, even mid-round.
        signal.notify_all();
        return token;
    }

    void join_generation(Word token) const noexcept {
        for (std::size_t id = 0; id < workers; ++id) {
            unsigned spins = 0;
            while (participants[id].completed.load(std::memory_order_acquire) != token) {
                if (++spins == 1024) {
                    spins = 0;
                    std::this_thread::yield();
                } else {
                    relax_cpu();
                }
            }
        }
    }

    void spin_until_change(Word seen) const noexcept {
        const auto start = Clock::now();
        bool backoff = false;
        do {
            // Poll eagerly first. After that, a WAITPKG-capable worker can
            // spend most of a long inter-layer gap in short TPAUSE intervals.
            for (unsigned polls = backoff ? 8 : 64; polls; --polls) {
                if (signal.load(std::memory_order_relaxed) != seen) {
                    return;
                }
                if (backoff) {
                    timed_pause();
                } else {
                    relax_cpu();
                }
            }
            backoff = waitpkg;
        } while (std::chrono::duration_cast<std::chrono::microseconds>(
                     Clock::now() - start) < watchdog);
    }

    void worker_loop(std::size_t id, int cpu) noexcept {
        auto& self = participants[id];
        self.pinned = pin_current_thread(cpu);
        Word seen = 0;
        self.completed.store(seen, std::memory_order_release);
        bool spinning = false;
        for (;;) {
            if (spinning) {
                spin_until_change(seen);
            }

            if (signal.load(std::memory_order_relaxed) == seen) {
                self.parked.store(true, std::memory_order_relaxed);
                // wait rechecks the generation, closing the spin-to-park race.
                signal.wait(seen, std::memory_order_relaxed);
            }
            seen = signal.load(std::memory_order_acquire);
            const Word command = seen & command_mask;
            if (command == stop) {
                return;
            }
            self.parked.store(false, std::memory_order_relaxed);
            if (command == run_once || command == run_in_round) {
                execute(id);
            }
            spinning = command == wake || command == run_in_round;
            if (!spinning) {
                self.parked.store(true, std::memory_order_relaxed);
            }
            // The coordinator may destroy the callback as soon as it acquires
            // this acknowledgement. Do not touch the job again until signaled.
            self.completed.store(seen, std::memory_order_release);
        }
    }

    void execute(std::size_t id) noexcept {
        auto& self = participants[id];
        try {
            const auto first = boundary(job.prefix, self.weight_begin, total_weight);
            const auto last = boundary(job.prefix, self.weight_end, total_weight);
            job.invoke(job.context, first, last, id);

            // Claim shrinking, disjoint slices of the shared tail. The CAS is
            // relaxed because publication and completion carry all user data.
            if (job.prefix == job.count) {
                return;
            }
            auto pos = job.next.load(std::memory_order_relaxed);
            while (pos < job.count) {
                const auto batch = std::max<std::size_t>(1, (job.count - pos) / (workers + 1) / 2);
                const auto end = pos + batch;
                if (job.next.compare_exchange_weak(pos, end, std::memory_order_relaxed)) {
                    job.invoke(job.context, pos, end, id);
                    pos = job.next.load(std::memory_order_relaxed);
                }
            }
        } catch (...) {
            self.error = std::current_exception();
        }
    }

    void run(std::size_t count, void* context, Slice invoke) {
        if (!count) {
            return;
        }
        if (!workers) {
            invoke(context, 0, count, 0);
            return;
        }
        job.count = count;
        const auto prefix = count - count / 8;
        job.prefix = prefix < workers + 1 ? count : prefix;
        job.next.store(job.prefix, std::memory_order_relaxed);
        job.context = context;
        job.invoke = invoke;
        const auto token = publish(depth ? run_in_round : run_once);
        execute(workers);
        join_generation(token);

        std::exception_ptr error;
        for (std::size_t id = 0; id <= workers; ++id) {
            if (participants[id].error) {
                error = participants[id].error;
                participants[id].error = nullptr;
            }
        }
        if (error) {
            std::rethrow_exception(error);
        }
    }

    const std::size_t workers;
    const std::chrono::microseconds watchdog;
    const bool waitpkg;
    Word total_weight = 0;
    std::unique_ptr<Participant[]> participants;
    std::vector<std::thread> threads;
    std::size_t depth = 0;
    Word generation = 0;

    alignas(cache_line) std::atomic<Word> signal{0};
    struct alignas(cache_line) Job {
        std::size_t count;
        std::size_t prefix;
        void* context;
        Slice invoke;
        alignas(cache_line) std::atomic<std::size_t> next{0};
    } job{};
};

RoundPool::RoundPool(std::size_t worker_count, const PoolOptions& options)
    : impl_(std::make_unique<Impl>(worker_count, options)) {}

RoundPool::~RoundPool() = default;

void RoundPool::begin_round() noexcept {
    if (impl_->depth++ == 0) {
        impl_->join_generation(impl_->publish(wake));
    }
}

void RoundPool::end_round() noexcept {
    if (impl_->depth && --impl_->depth == 0) {
        impl_->join_generation(impl_->publish(park));
    }
}

void RoundPool::submit(std::size_t count, void* context, Slice invoke) {
    impl_->run(count, context, invoke);
}

std::size_t RoundPool::worker_count() const noexcept { return impl_->workers; }

std::size_t RoundPool::parked_workers() const noexcept {
    std::size_t parked = 0;
    for (std::size_t id = 0; id < impl_->workers; ++id) {
        parked += impl_->participants[id].parked.load(std::memory_order_relaxed);
    }
    return parked;
}

bool RoundPool::worker_pinned(std::size_t id) const noexcept {
    return id < impl_->workers && impl_->participants[id].pinned;
}

bool RoundPool::using_waitpkg() const noexcept { return impl_->waitpkg; }

}  // namespace hybrid
