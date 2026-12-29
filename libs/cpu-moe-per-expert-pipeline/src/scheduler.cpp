#include "moe/scheduler.hpp"

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace moe {
namespace {

using Word = std::uint32_t;
using Atomic = std::atomic<Word>;
static_assert(Atomic::is_always_lock_free);

struct alignas(64) Expert {
    Atomic remaining_p1{0};
    Atomic next_p2{0};
};

struct alignas(64) WorkerStats {
    std::uint64_t wait_ns = 0;
};

// Parking is only needed when idle. Task claims never wait on a lock.
void wait_for_change(Atomic& event, Word observed) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    for (int i = 0; i < 128; ++i) {
        if (event.load(std::memory_order_acquire) != observed) {
            return;
        }
        _mm_pause();
    }
#endif
    event.wait(observed, std::memory_order_acquire);
}

template<bool Profile, class Wait>
void measure_wait(WorkerStats& stats, Wait wait) noexcept {
    if constexpr (Profile) {
        using namespace std::chrono;
        const auto start = steady_clock::now();
        wait();
        stats.wait_ns += duration_cast<nanoseconds>(steady_clock::now() - start).count();
    } else {
        wait();
    }
}

} // namespace

void Batch::validate() const {
    if (!experts || experts > max_experts || !tokens || tokens > max_tokens ||
        !p1_tiles || p1_tiles > max_tiles || !p2_tiles || p2_tiles > max_tiles) {
        throw std::invalid_argument("invalid MoE batch or tile count");
    }
}

struct Pool::Impl {
    const Word count;
    std::vector<std::thread> threads;
    std::vector<WorkerStats> worker_stats;
    std::atomic_flag busy{};
    bool stopping = false;
    bool profile = false;
    Schedule schedule{};
    Work work{};

    alignas(64) Atomic epoch{0};
    alignas(64) Atomic completed{0};
    alignas(64) Atomic finishing{0};
    alignas(64) Atomic next_p1{0};
    alignas(64) Atomic next_p2{0};
    alignas(64) Atomic arrivals{0};
    alignas(64) Atomic ready{0};
    std::array<Expert, max_experts> experts{};

    explicit Impl(Word n) : count(n) {
        if (!n || n > max_workers) {
            throw std::invalid_argument("invalid worker count");
        }
        worker_stats.resize(n);
        threads.reserve(n);
        try {
            for (Word id = 0; id < n; ++id) {
                threads.emplace_back([this, id] { worker(id); });
            }
        } catch (...) {
            stop();
            throw;
        }
    }

    ~Impl() { stop(); }

    void stop() noexcept {
        stopping = true;
        epoch.fetch_add(1, std::memory_order_release);
        epoch.notify_all();
        for (auto& thread : threads) {
            thread.join();
        }
    }

    void submit(Work job, Schedule mode, RoundStats* stats) {
        job.batch.validate();
        if (!job.phase1 || !job.phase2 ||
            (mode != Schedule::per_expert && mode != Schedule::two_barrier)) {
            throw std::invalid_argument("invalid kernels or schedule");
        }
        if (busy.test_and_set(std::memory_order_acquire)) {
            throw std::logic_error("pool already running");
        }

        work = job;
        schedule = mode;
        profile = stats != nullptr;
        finishing.store(count, std::memory_order_relaxed);
        next_p1.store(0, std::memory_order_relaxed);
        if (mode == Schedule::two_barrier) {
            arrivals.store(count, std::memory_order_relaxed);
            next_p2.store(0, std::memory_order_relaxed);
        } else {
            ready.store(0, std::memory_order_relaxed);
            for (Word e = 0; e < job.batch.experts; ++e) {
                experts[e].remaining_p1.store(job.batch.p1_tiles, std::memory_order_relaxed);
                experts[e].next_p2.store(0, std::memory_order_relaxed);
            }
        }

        // Every worker acknowledges each epoch before the caller can advance it.
        const Word previous = epoch.fetch_add(1, std::memory_order_release);
        epoch.notify_all();
        completed.wait(previous, std::memory_order_acquire);
        if (stats) {
            stats->dependency_wait_ns = 0;
            for (const auto& local : worker_stats) {
                stats->dependency_wait_ns += local.wait_ns;
            }
        }
        busy.clear(std::memory_order_release);
    }

    void worker(Word id) noexcept {
        Word seen = 0;
        for (;;) {
            epoch.wait(seen, std::memory_order_acquire);
            seen = epoch.load(std::memory_order_acquire);
            if (stopping) {
                return;
            }
            if (profile) {
                worker_stats[id].wait_ns = 0;
                execute<true>(id);
            } else {
                execute<false>(id);
            }
            // Collect writes from all workers before signaling the submitter.
            if (finishing.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                completed.store(seen, std::memory_order_release);
                completed.notify_one();
            }
        }
    }

    template<bool Profile>
    void execute(Word id) noexcept {
        const auto [k, m, n1, n2] = work.batch;
        auto& stats = worker_stats[id];
        if (schedule == Schedule::two_barrier) {
            for (;;) {
                const Word t = next_p1.fetch_add(1, std::memory_order_relaxed);
                if (t >= k * n1) {
                    break;
                }
                work.phase1(work.context, {t % k, t / k, m, id});
            }

            if (arrivals.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                arrivals.notify_all();
            } else {
                measure_wait<Profile>(stats, [&] {
                    while (const Word left = arrivals.load(std::memory_order_acquire)) {
                        wait_for_change(arrivals, left);
                    }
                });
            }

            for (;;) {
                const Word t = next_p2.fetch_add(1, std::memory_order_relaxed);
                if (t >= k * n2) {
                    return;
                }
                work.phase2(work.context, {t / n2, t % n2, m, id});
            }
        }

        const Word all = (1u << k) - 1;
        Word drained = 0; // local, bits only added after the last P2 claim
        bool more_p1 = true;
        bool prefer_p1 = false;
        while (drained != all) {
            const Word published = ready.load(std::memory_order_acquire);
            const Word available = published & ~drained;
            // Alternate when both phases have work so a stream of Down tiles
            // cannot postpone launching the last Gate/Up tiles.
            if (more_p1 && (prefer_p1 || !available)) {
                const Word t = next_p1.fetch_add(1, std::memory_order_relaxed);
                if (t >= k * n1) {
                    more_p1 = false;
                    continue;
                }
                const Word e = t % k;
                work.phase1(work.context, {e, t / k, m, id});
                // The last decrement acquires every producer's hidden rows.
                // Release RMWs on ready preserve earlier publications too.
                if (experts[e].remaining_p1.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    ready.fetch_or(1u << e, std::memory_order_release);
                    ready.notify_all();
                }
                prefer_p1 = false;
            } else if (available) {
                const Word e = std::countr_zero(available);
                auto& cursor = experts[e].next_p2;
                if (cursor.load(std::memory_order_relaxed) >= n2) {
                    drained |= 1u << e;
                    continue;
                }
                const Word row = cursor.fetch_add(1, std::memory_order_relaxed);
                if (row + 1 >= n2) {
                    drained |= 1u << e;
                }
                if (row < n2) {
                    work.phase2(work.context, {e, row, m, id});
                    prefer_p1 = true;
                }
            } else {
                // All P1 tickets are out. No already-published expert can
                // gain new rows, so a new ready bit is the only work source.
                measure_wait<Profile>(stats, [&] { wait_for_change(ready, published); });
            }
        }
    }
};

Pool::Pool(Word workers) : impl_(std::make_unique<Impl>(workers)) {}
Pool::~Pool() = default;

Word Pool::workers() const noexcept { return impl_->count; }

void Pool::run(Work work, Schedule schedule, RoundStats* stats) {
    impl_->submit(work, schedule, stats);
}

} // namespace moe
