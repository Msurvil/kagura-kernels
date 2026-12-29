#include "spin_park/controller.hpp"

#include "spin_hint.hpp"

#include <atomic>
#include <exception>
#include <limits>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace spin_park {
namespace {

using Word = std::atomic<std::uint32_t>;
static_assert(Word::is_always_lock_free);
using Clock = SpinPolicy::Clock;

class ProducerGuard {
public:
    explicit ProducerGuard(std::atomic_flag& busy) : busy_(busy) {
        if (busy_.test_and_set(std::memory_order_acquire)) {
            throw std::logic_error("overlapping spin_park producer operations");
        }
    }
    ~ProducerGuard() { busy_.clear(std::memory_order_release); }
    ProducerGuard(const ProducerGuard&) = delete;
    ProducerGuard& operator=(const ProducerGuard&) = delete;

private:
    std::atomic_flag& busy_;
};

} // namespace

struct AdaptiveSpinParkController::Impl {
    explicit Impl(std::size_t workers, SpinConfig config)
        : size(workers), timed(config.use_tpause && detail::has_waitpkg()), policy(config) {
        if (workers == 0 || workers > std::numeric_limits<std::uint32_t>::max()) {
            throw std::invalid_argument("worker count must fit in a nonzero uint32_t");
        }
        threads.reserve(size);
        try {
            for (std::size_t i = 0; i < size; ++i) {
                threads.emplace_back([this, i] { run(i); });
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ~Impl() { shutdown(); }

    const std::size_t size;
    const bool timed;
    std::vector<std::thread> threads;
    std::atomic_flag busy{};
    SpinPolicy policy;

    // Keep the hot polling line separate from parking and completion traffic.
    alignas(64) Word epoch{0};
    Word budget{0};
    bool stopping = false;
    std::size_t count{};
    void* context{};
    Callback invoke{};
    alignas(64) Word parked{0};
    alignas(64) Word remaining{0};
    std::atomic_flag failed{};
    std::exception_ptr error;

    void publish() noexcept {
        // Dekker pairing with park(): either we see a registered sleeper,
        // or its second epoch load sees the publication. Both cannot miss.
        epoch.fetch_add(1, std::memory_order_seq_cst);
        if (parked.load(std::memory_order_seq_cst) != 0) {
            epoch.notify_all();
        }
    }

    void park(std::uint32_t seen) noexcept {
        parked.fetch_add(1, std::memory_order_seq_cst);
        if (epoch.load(std::memory_order_seq_cst) == seen) {
            epoch.wait(seen, std::memory_order_acquire);
        }
        parked.fetch_sub(1, std::memory_order_seq_cst);
    }

    void await_work(std::uint32_t seen) noexcept {
        const auto us = budget.load(std::memory_order_acquire);
        if (us != 0) {
            const auto deadline = Clock::now() + std::chrono::microseconds(us);
            unsigned polls = 0;
            do {
                if (epoch.load(std::memory_order_acquire) != seen) {
                    return;
                }
                if (budget.load(std::memory_order_acquire) == 0) {
                    break;
                }
                detail::spin_hint(timed);
                // The producer may share this CPU even with spare logical cores.
                if (++polls == 16) {
                    std::this_thread::yield();
                    polls = 0;
                }
            } while (Clock::now() < deadline);
        }
        park(seen);
    }

    void run(std::size_t worker) noexcept {
        // Start at zero even if the first job was published before thread entry.
        std::uint32_t seen = 0;
        for (;;) {
            await_work(seen);
            seen = epoch.load(std::memory_order_acquire);
            if (stopping) {
                return;
            }
            try {
                for (std::size_t i = worker; i < count; i += size) {
                    invoke(context, i);
                    if (count - i <= size) {
                        break; // The next stride may overflow size_t.
                    }
                }
            } catch (...) {
                if (!failed.test_and_set(std::memory_order_relaxed)) {
                    error = std::current_exception();
                }
            }
            // Each decrement acquires all preceding workers' writes. The
            // producer acquires the final zero before reusing the job fields.
            if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                remaining.notify_one();
            }
        }
    }

    void shutdown() noexcept {
        stopping = true;
        publish();
        for (auto& thread : threads) {
            thread.join();
        }
    }
};

AdaptiveSpinParkController::AdaptiveSpinParkController(std::size_t workers, SpinConfig config)
    : impl_(std::make_unique<Impl>(workers, config)) {}

AdaptiveSpinParkController::~AdaptiveSpinParkController() = default;

void AdaptiveSpinParkController::dispatch(std::size_t count, void* context, Callback invoke) {
    auto& pool = *impl_;
    ProducerGuard guard(pool.busy);
    const auto us = pool.policy.observe(Clock::now());
    pool.count = count;
    pool.context = context;
    pool.invoke = invoke;
    pool.failed.clear(std::memory_order_relaxed);
    pool.remaining.store(static_cast<std::uint32_t>(pool.size), std::memory_order_relaxed);
    pool.budget.store(us, std::memory_order_release);
    pool.publish();

    auto pending = pool.remaining.load(std::memory_order_acquire);
    while (pending != 0) {
        pool.remaining.wait(pending, std::memory_order_acquire);
        pending = pool.remaining.load(std::memory_order_acquire);
    }
    if (pool.error) {
        std::rethrow_exception(std::exchange(pool.error, {}));
    }
}

void AdaptiveSpinParkController::end_round() {
    ProducerGuard guard(impl_->busy);
    impl_->budget.store(0, std::memory_order_release);
    impl_->policy.end_round();
}

ArrivalStats AdaptiveSpinParkController::arrival_stats() const {
    ProducerGuard guard(impl_->busy);
    return impl_->policy.stats();
}

std::uint32_t AdaptiveSpinParkController::spin_budget_us() const noexcept {
    return impl_->budget.load(std::memory_order_acquire);
}

std::size_t AdaptiveSpinParkController::parked_workers() const noexcept {
    return impl_->parked.load(std::memory_order_acquire);
}

std::size_t AdaptiveSpinParkController::worker_count() const noexcept {
    return impl_->size;
}

bool AdaptiveSpinParkController::tpause_enabled() const noexcept {
    return impl_->timed;
}

} // namespace spin_park
