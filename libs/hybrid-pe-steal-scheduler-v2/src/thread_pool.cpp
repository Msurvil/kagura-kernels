// SPDX-License-Identifier: MIT
#include "platform.hpp"

#include <algorithm>
#include <atomic>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

namespace hybrid {
namespace {

using Clock = std::chrono::steady_clock;

double calibrate() noexcept {
    // A dependent integer chain gives a reproducible unit of work. Use the
    // shortest sample to reduce the effect of preemption during startup.
    constexpr unsigned iterations = 100'000;
    std::uint64_t x = 1;
    double best = 0;
    for (int sample = 0; sample < 5; ++sample) {
        const auto start = Clock::now();
        for (unsigned i = 0; i < iterations; ++i) {
            x = (x ^ (x >> 17)) * 0x9e3779b97f4a7c15ULL + i;
        }
        [[maybe_unused]] volatile auto result = x;
        const std::chrono::duration<double, std::micro> elapsed = Clock::now() - start;
        best = std::max(best, iterations / std::max(0.001, elapsed.count()));
    }
    return best;
}

static_assert(std::atomic<std::size_t>::is_always_lock_free);

// A range is published once and only shrinks. Owner and thieves both remove
// chunks from the high end. The successful CAS is the sole claim on [low,high).
struct alignas(64) Range {
    std::size_t begin{};
    std::size_t end{};
    std::atomic<std::size_t> tail{0};

    bool claim(std::size_t grain, std::size_t& low, std::size_t& high) noexcept {
        high = tail.load(std::memory_order_relaxed);
        while (high > begin) {
            low = high - std::min(grain, high - begin);
            if (tail.compare_exchange_weak(high, low, std::memory_order_relaxed)) return true;
        }
        return false;
    }
};

// Keep the shared cursor separate from counters updated by just this worker.
struct alignas(64) Slot {
    Range range;
    alignas(64) std::size_t executed{};
    std::size_t stolen{};
    std::exception_ptr error;
    int pin_error{};
    std::atomic<IdleState> state{IdleState::parked};
    std::atomic<std::uint64_t> spin_windows{0};
    std::atomic<std::uint64_t> parks{0};
};

enum class Command { open, weighted, equal, park, stop };

} // namespace

struct ThreadPool::Impl {
    TopologyConfig topology;
    const std::size_t size;
    const std::chrono::microseconds spin;
    const bool waitpkg;
    std::unique_ptr<Slot[]> slots;
    std::vector<long double> prefix;
    std::vector<std::thread> threads;
    std::mutex submit_lock;
    bool in_round = false;

    // One outstanding command at a time. Workers acquire a new generation
    // before reading the job. The last arrival releases all worker writes
    // back to the submitter, including uses of the borrowed callback.
    alignas(64) std::atomic<std::uint32_t> generation{0};
    alignas(64) std::atomic<std::uint32_t> pending{0};
    alignas(64) Command command = Command::park;
    std::size_t grain{};
    void* context{};
    Invoke invoke{};

    Impl(TopologyConfig config, IdleOptions idle)
        : topology(std::move(config)), size(topology.workers().size()), spin(idle.spin),
          waitpkg(idle.allow_waitpkg && detail::has_waitpkg()),
          slots(std::make_unique<Slot[]>(size)), prefix(size) {
        if (spin.count() < 0 || size == 0 || size > std::numeric_limits<std::uint32_t>::max()) {
            throw std::invalid_argument("invalid thread pool configuration");
        }
    }

    void start() {
        threads.reserve(size);
        pending.store(static_cast<std::uint32_t>(size), std::memory_order_relaxed);
        for (std::size_t id = 0; id < size; ++id) {
            threads.emplace_back([this, id] { run(id); });
        }
        wait_for_all();
        long double max_rate = 0;
        for (std::size_t id = 0; id < size; ++id) {
            if (slots[id].pin_error != 0) {
                throw std::system_error(slots[id].pin_error, std::system_category(),
                                        "cannot pin worker");
            }
            max_rate = std::max<long double>(max_rate, topology.workers_[id].throughput);
        }
        long double total = 0;
        for (std::size_t id = 0; id < size; ++id) {
            total += topology.workers_[id].throughput / max_rate;
            prefix[id] = total;
        }
        for (auto& value : prefix) value /= total;
    }

    ~Impl() {
        // Also handles partial startup if a thread could not be created.
        publish(Command::stop);
        for (auto& thread : threads) thread.join();
    }

    void publish(Command next) noexcept {
        command = next;
        generation.fetch_add(1, std::memory_order_release);
        generation.notify_all();
    }

    void broadcast(Command next) noexcept {
        pending.store(static_cast<std::uint32_t>(size), std::memory_order_relaxed);
        publish(next);
        wait_for_all();
    }

    void wait_for_all() noexcept {
        auto left = pending.load(std::memory_order_acquire);
        while (left != 0) {
            pending.wait(left, std::memory_order_acquire);
            left = pending.load(std::memory_order_acquire);
        }
    }

    void arrive() noexcept {
        if (pending.fetch_sub(1, std::memory_order_acq_rel) == 1) pending.notify_one();
    }

    void park_idle(Slot& slot, std::uint32_t seen, bool acknowledge) noexcept {
        slot.parks.fetch_add(1, std::memory_order_relaxed);
        slot.state.store(IdleState::parked, std::memory_order_release);
        if (acknowledge) arrive();
        generation.wait(seen, std::memory_order_acquire);
    }

    void finish_and_wait(Slot& slot, std::uint32_t seen, bool hot) noexcept {
        if (!hot || spin.count() == 0) {
            park_idle(slot, seen, true);
            return;
        }

        const auto start = Clock::now();
        slot.spin_windows.fetch_add(1, std::memory_order_relaxed);
        slot.state.store(IdleState::spinning, std::memory_order_release);
        arrive();
        do {
            for (int i = 0; i < 8; ++i) {
                if (generation.load(std::memory_order_relaxed) != seen) return;
                detail::idle_hint(waitpkg);
            }
        } while (std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start) < spin);
        park_idle(slot, seen, false);
    }

    void run(std::size_t id) noexcept {
        auto& slot = slots[id];
        if (!topology.is_synthetic()) {
            auto& core = topology.workers_[id];
            slot.pin_error = detail::pin_current(core);
            if (!slot.pin_error) core.throughput = calibrate();
        }

        std::uint32_t seen = 0;
        bool hot = false;
        for (;;) {
            finish_and_wait(slot, seen, hot);
            seen = generation.load(std::memory_order_acquire);
            const Command next = command;
            if (next == Command::stop) return;
            hot = next != Command::park;
            if (next == Command::weighted || next == Command::equal) {
                slot.state.store(IdleState::running, std::memory_order_relaxed);
                try {
                    execute(id, next);
                } catch (...) {
                    slot.error = std::current_exception();
                }
            }
        }
    }

    void execute(std::size_t id, Command mode) {
        auto& self = slots[id];
        self.executed = self.stolen = 0;
        if (mode == Command::equal) {
            for (auto i = self.range.begin; i < self.range.end; ++i) {
                invoke(context, i, id);
                ++self.executed;
            }
            return;
        }
        // Local range first. Since no one pushes, one circular pass through
        // the other ranges is sufficient, even when some workers start late.
        for (std::size_t step = 0; step < size; ++step) {
            auto& range = slots[(id + step) % size].range;
            std::size_t low, high;
            while (range.claim(grain, low, high)) {
                for (auto i = low; i < high; ++i) invoke(context, i, id);
                self.executed += high - low;
                if (step) self.stolen += high - low;
            }
        }
    }

    void partition(std::size_t count, bool weighted) noexcept {
        std::size_t begin = 0;
        for (std::size_t id = 0; id < size; ++id) {
            auto& range = slots[id].range;
            range.begin = begin;
            if (weighted) {
                // Round cumulative boundaries, not individual lengths. Clamp
                // before conversion even where long double is just binary64.
                const long double cut = prefix[id] * static_cast<long double>(count) + 0.5L;
                range.end = cut >= static_cast<long double>(count)
                                ? count : static_cast<std::size_t>(cut);
            } else {
                range.end = begin + count / size + (id < count % size ? 1 : 0);
            }
            range.tail.store(range.end, std::memory_order_relaxed);
            begin = range.end;
        }
    }
};

ThreadPool::ThreadPool(TopologyConfig topology, IdleOptions idle)
    : impl_(std::make_unique<Impl>(std::move(topology), idle)) {
    impl_->start();
}

ThreadPool::~ThreadPool() = default;

const TopologyConfig& ThreadPool::topology() const noexcept { return impl_->topology; }
bool ThreadPool::uses_waitpkg() const noexcept { return impl_->waitpkg; }

WorkerStats ThreadPool::stats(std::size_t worker) const {
    std::lock_guard lock(impl_->submit_lock);
    if (worker >= impl_->size) throw std::out_of_range("worker index");
    const auto& slot = impl_->slots[worker];
    return {slot.range.begin, slot.range.end, slot.executed, slot.stolen,
            slot.spin_windows.load(), slot.parks.load(), slot.state.load(),
            !impl_->topology.is_synthetic() && !slot.pin_error};
}

void ThreadPool::begin_round() {
    std::lock_guard lock(impl_->submit_lock);
    if (impl_->in_round) throw std::logic_error("round already open");
    impl_->in_round = true;
    impl_->broadcast(Command::open);
}

void ThreadPool::end_round() {
    std::lock_guard lock(impl_->submit_lock);
    if (!impl_->in_round) throw std::logic_error("no open round");
    impl_->in_round = false;
    impl_->broadcast(Command::park);
}

void ThreadPool::submit(std::size_t count, std::size_t grain, bool weighted,
                        void* ctx, Invoke invoke) {
    std::lock_guard lock(impl_->submit_lock);
    if (!impl_->in_round) throw std::logic_error("begin_round required");
    if (!grain) throw std::invalid_argument("grain must be positive");
    impl_->partition(count, weighted);
    impl_->context = ctx;
    impl_->invoke = invoke;
    impl_->grain = grain;
    impl_->broadcast(weighted ? Command::weighted : Command::equal);
    impl_->context = nullptr;
    std::exception_ptr failure;
    for (std::size_t i = 0; i < impl_->size; ++i) {
        auto& error = impl_->slots[i].error;
        if (error) failure = std::exchange(error, nullptr);
    }
    if (failure) std::rethrow_exception(failure);
}

} // namespace hybrid
