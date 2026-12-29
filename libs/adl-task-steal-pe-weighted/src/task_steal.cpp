// SPDX-License-Identifier: MIT
#include <adl/task_steal.hpp>
#include "detail.hpp"

#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace adl {
namespace {
using Count = std::uint32_t;
constexpr auto max_count = std::numeric_limits<Count>::max();

struct Worker {
    detail::RangeDeque queue;
    alignas(64) WorkerStats stats;
    Core kind;
};
static_assert(alignof(Worker) == 64 && sizeof(Worker) % 64 == 0);

// Apportion whole blocks by largest remainder. There are only two distinct
// quotas, so no sorting or scratch storage is needed.
struct Share {
    Count base = 0;
    Count extra = 0;

    Count next() noexcept {
        if (extra == 0) return base;
        --extra;
        return base + 1;
    }
};

void partition(Worker* workers, Count n, Count p_count, Count blocks, double ratio) noexcept {
    const Count e_count = n - p_count;
    const double total = p_count * ratio + e_count;
    const double p_quota = p_count ? blocks * ratio / total : 0;
    const double e_quota = e_count ? blocks / total : 0;
    Share p{static_cast<Count>(p_quota)};
    Share e{static_cast<Count>(e_quota)};
    const Count remaining = blocks - p.base * p_count - e.base * e_count;
    if (p_quota - p.base >= e_quota - e.base) {
        p.extra = std::min(p_count, remaining);
        e.extra = remaining - p.extra;
    } else {
        e.extra = std::min(e_count, remaining);
        p.extra = remaining - e.extra;
    }
    Count offset = 0;
    for (Count i = 0; i < n; ++i) {
        auto& w = workers[i];
        const Count width = ratio == 1.0
            ? blocks / n + static_cast<Count>(i < blocks % n)
            : (w.kind == Core::performance ? p : e).next();
        w.stats = {offset, offset + width};
        offset += width;
        w.queue.reset(w.stats.begin, w.stats.end);
    }
}

Count checked_size(std::span<const Core> cores, Options options) {
    if (cores.empty() || cores.size() > max_count)
        throw std::invalid_argument("expected 1..UINT32_MAX workers");
    for (auto kind : cores) {
        if (kind != Core::performance && kind != Core::efficiency)
            throw std::invalid_argument("unknown core kind");
    }
    if (!(options.initial_ratio >= detail::min_ratio && options.initial_ratio <= detail::max_ratio))
        throw std::invalid_argument("initial P:E ratio outside [1/16, 16]");
    if (!(options.alpha >= 0 && options.alpha <= 1))
        throw std::invalid_argument("EMA alpha outside [0, 1]");
    return static_cast<Count>(cores.size());
}
} // namespace

struct Scheduler::Impl {
    const Count count;
    const Options options;
    double ratio;
    Count p_count = 0;
    std::unique_ptr<Worker[]> workers;
    std::vector<Count> ends; // exclusive prefix sums of expert block counts
    std::vector<std::thread> threads;

    alignas(64) std::atomic<Count> epoch{0};
    alignas(64) std::atomic<Count> pending{0};

    struct Job {
        std::span<const Expert> experts;
        Count height;
        Policy policy;
        void* context;
        Function invoke;
    };
    alignas(64) Job job{};
    bool stopping = false;

    Impl(std::span<const Core> cores, Options opts)
        : count(checked_size(cores, opts)), options(opts), ratio(opts.initial_ratio),
          workers(std::make_unique<Worker[]>(count)), ends(opts.max_experts) {
        for (Count i = 0; i < count; ++i) {
            workers[i].kind = cores[i];
            if (cores[i] == Core::performance) ++p_count;
        }
        threads.reserve(count - 1);
        try {
            for (Count i = 1; i < count; ++i)
                threads.emplace_back([this, i] { listen(i); });
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ~Impl() { shutdown(); }

    void publish() noexcept {
        epoch.fetch_add(1, std::memory_order_release);
        epoch.notify_all();
    }

    void shutdown() noexcept {
        stopping = true;
        publish();
        for (auto& thread : threads) thread.join();
    }

    void listen(Count id) noexcept {
        Count seen = 0;
        for (;;) {
            epoch.wait(seen, std::memory_order_acquire);
            // Each published job must finish on every worker before the
            // epoch can advance again, even across unsigned wraparound.
            seen = epoch.load(std::memory_order_relaxed);
            if (stopping) return;
            execute(id);
            if (pending.fetch_sub(1, std::memory_order_release) == 1)
                pending.notify_one();
        }
    }

    Count prepare(std::span<const Expert> experts, Count height) {
        if (!height) throw std::invalid_argument("zero rows per tile");
        if (experts.size() > ends.size()) throw std::length_error("expert capacity exceeded");
        Count blocks = 0;
        for (std::size_t i = 0; i < experts.size(); ++i) {
            const auto [rows, units] = experts[i];
            if (!units) throw std::invalid_argument("zero units per row");
            const Count tiles = rows / height + static_cast<Count>(rows % height != 0);
            if (tiles > max_count - blocks) throw std::length_error("too many tiles");
            blocks += tiles;
            ends[i] = blocks;
        }
        return blocks;
    }

    void execute(Count id) noexcept {
        using Clock = std::chrono::steady_clock;
        auto& self = workers[id];
        auto result = self.stats;
        Count expert = 0;
        const auto process = [&](Count index) noexcept {
            if (index >= ends[expert] || (expert && index < ends[expert - 1])) {
                expert = static_cast<Count>(std::upper_bound(
                    ends.data(), ends.data() + job.experts.size(), index) - ends.data());
            }
            const Count local = index - (expert ? ends[expert - 1] : 0);
            const Count first = local * job.height;
            const auto [rows, units] = job.experts[expert];
            const Count length = std::min(rows - first, job.height);
            const auto start = Clock::now();
            job.invoke(job.context, id, {index, expert, first, first + length});
            result.busy += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
            result.work_units += static_cast<double>(length) * units;
            ++result.executed;
        };

        if (job.policy == Policy::weighted_steal) {
            Count index;
            while (self.queue.pop(index)) process(index);
            // No pushes during a dispatch. Once a queue is empty, it stays
            // empty, so one circular pass suffices and needs no idle barrier.
            Count victim = id;
            for (Count step = 1; step < count; ++step) {
                if (++victim == count) victim = 0;
                while (workers[victim].queue.steal(index)) {
                    process(index);
                    ++result.stolen;
                }
            }
        } else {
            for (Count i = result.begin; i < result.end; ++i) process(i);
        }
        self.stats = result;
    }

    void dispatch(Job next) {
        if (next.policy != Policy::uniform_static && next.policy != Policy::weighted_static &&
            next.policy != Policy::weighted_steal)
            throw std::invalid_argument("unknown scheduling policy");
        const Count blocks = prepare(next.experts, next.height);
        const bool uniform = next.policy == Policy::uniform_static;
        partition(workers.get(), count, p_count, blocks, uniform ? 1.0 : ratio);
        if (blocks == 0) return;

        job = next;
        if (count > 1) {
            pending.store(count - 1, std::memory_order_relaxed);
            publish();
        }
        execute(0);
        // The release sequence on pending publishes every worker's writes,
        // including writes to the caller's output buffers.
        for (auto left = pending.load(std::memory_order_acquire); left != 0;
             left = pending.load(std::memory_order_acquire))
            pending.wait(left, std::memory_order_relaxed);
        job = {};

        if (!uniform) {
            detail::Sample p, e;
            for (Count i = 0; i < count; ++i) {
                const auto& w = workers[i];
                (w.kind == Core::performance ? p : e).add(w.stats);
            }
            ratio = detail::update_ratio(ratio, options.alpha, p, e);
        }
    }
};

Scheduler::Scheduler(std::span<const Core> cores, Options options)
    : impl_(std::make_unique<Impl>(cores, options)) {}
Scheduler::~Scheduler() = default;
std::size_t Scheduler::size() const noexcept { return impl_->count; }
double Scheduler::ratio() const noexcept { return impl_->ratio; }

WorkerStats Scheduler::stats(std::size_t worker) const {
    if (worker >= size()) throw std::out_of_range("invalid worker index");
    return impl_->workers[worker].stats;
}

void Scheduler::run(std::span<const Expert> experts, Count height, Policy policy,
                    void* context, Function invoke) {
    impl_->dispatch({experts, height, policy, context, invoke});
}

} // namespace adl
