#include <adl/atomic_wait_park_pool.hpp>

#include "spin.hpp"

#include <atomic>
#include <exception>
#include <stdexcept>
#include <thread>
#include <utility>

namespace adl {

namespace {

// A callback attempting to dispatch on its own pool must fail without blocking.
class control_guard {
public:
    explicit control_guard(std::atomic_flag& busy) : busy_(busy) {
        if (busy_.test_and_set(std::memory_order_acquire)) {
            throw std::logic_error("overlapping pool control calls");
        }
    }
    ~control_guard() { busy_.clear(std::memory_order_release); }
    control_guard(const control_guard&) = delete;
    control_guard& operator=(const control_guard&) = delete;

private:
    std::atomic_flag& busy_;
};

// Use 32-bit wait words for native address-based waits on common platforms.
using word = std::atomic<std::uint32_t>;

struct alignas(64) worker {
    word needs_wake{0};
    std::thread thread;
    std::exception_ptr error;
};

} // namespace

struct atomic_wait_park_pool::impl {
    const std::size_t count;
    const spin_options options;
    const spin_mode mode;
    std::unique_ptr<worker[]> team;
    std::atomic_flag busy{};

    alignas(64) word generation{0};
    std::atomic<bool> hot{false};
    bool stopping = false;
    void* context = nullptr;
    callback invoke = nullptr;
    alignas(64) word remaining{0};

    impl(std::size_t workers, spin_options config)
        : count(workers), options(config), mode(detail::select_spin(config)) {
        if (count == 0 || !std::in_range<std::uint32_t>(count)) {
            throw std::invalid_argument("worker count must be in [1, UINT32_MAX]");
        }
        team = std::make_unique<worker[]>(count);
        try {
            for (std::size_t i = 0; i < count; ++i) {
                team[i].thread = std::thread([this, i] { worker_loop(i); });
            }
        } catch (...) {
            shutdown();
            throw;
        }
        wait_for_parking();
    }

    ~impl() { shutdown(); }

    void shutdown() noexcept {
        stopping = true;
        publish();
        for (std::size_t i = 0; i < count; ++i) {
            if (team[i].thread.joinable()) {
                team[i].thread.join();
            }
        }
    }

    void wait_for_parking() const noexcept {
        for (std::size_t i = 0; i < count; ++i) {
            auto& flag = team[i].needs_wake;
            if (flag.load(std::memory_order_acquire) == 0) {
                flag.wait(0, std::memory_order_acquire);
            }
        }
    }

    void publish() noexcept {
        // Dispatcher half of Dekker: publish, THEN inspect the wake flags.
        // Each dispatch is acknowledged by every worker before another can
        // start, so even a wrapping generation cannot skip past a waiter.
        generation.fetch_add(1, std::memory_order_seq_cst);
        for (std::size_t i = 0; i < count; ++i) {
            if (team[i].needs_wake.load(std::memory_order_seq_cst) != 0) {
                generation.notify_all();
                break;
            }
        }
    }

    std::uint32_t next_generation(worker& self, std::uint32_t seen) noexcept {
        for (unsigned i = 0; i < options.iterations && hot.load(std::memory_order_relaxed); ++i) {
            const auto current = generation.load(std::memory_order_acquire);
            if (current != seen) {
                return current;
            }
            detail::spin_once(mode);
        }

        // Worker half of Dekker: announce, THEN recheck. If the dispatcher
        // missed our flag, the SC recheck must see its new generation. If it
        // notified before wait started, wait's value check still catches it.
        self.needs_wake.store(1, std::memory_order_seq_cst);
        self.needs_wake.notify_one();
        auto current = generation.load(std::memory_order_seq_cst);
        if (current == seen) {
            generation.wait(seen, std::memory_order_acquire);
            current = generation.load(std::memory_order_acquire);
        }
        self.needs_wake.store(0, std::memory_order_seq_cst);
        return current;
    }

    void worker_loop(std::size_t index) noexcept {
        auto& self = team[index];
        std::uint32_t seen = 0;
        for (;;) {
            seen = next_generation(self, seen);
            if (stopping) {
                return;
            }
            if (invoke != nullptr) {
                try {
                    invoke(context, index);
                } catch (...) {
                    self.error = std::current_exception();
                }
            }
            // The release sequence joins all callback writes to the caller.
            if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                remaining.notify_one();
            }
        }
    }

    void wait_for_completion() const noexcept {
        if (hot.load(std::memory_order_relaxed)) {
            for (unsigned i = 0; i < options.iterations; ++i) {
                if (remaining.load(std::memory_order_acquire) == 0) {
                    return;
                }
                detail::spin_once(mode);
            }
        }
        while (const auto left = remaining.load(std::memory_order_acquire)) {
            remaining.wait(left, std::memory_order_acquire);
        }
    }

    void run(void* data, callback action) {
        // Publication makes these borrowed fields visible to the team. They
        // remain immutable until all workers have acknowledged the generation.
        context = data;
        invoke = action;
        remaining.store(static_cast<std::uint32_t>(count), std::memory_order_relaxed);
        publish();
        wait_for_completion();
        context = nullptr;
        invoke = nullptr;
        if (!hot.load(std::memory_order_relaxed)) {
            wait_for_parking();
        }

        // Clear every slot even when multiple callbacks threw.
        std::exception_ptr first;
        for (std::size_t i = 0; i < count; ++i) {
            if (team[i].error) {
                if (!first) {
                    first = team[i].error;
                }
                team[i].error = nullptr;
            }
        }
        if (first) {
            std::rethrow_exception(first);
        }
    }
};

atomic_wait_park_pool::atomic_wait_park_pool(std::size_t workers, spin_options options)
    : impl_(std::make_unique<impl>(workers, options)) {}

atomic_wait_park_pool::~atomic_wait_park_pool() = default;

std::size_t atomic_wait_park_pool::size() const noexcept { return impl_->count; }

spin_mode atomic_wait_park_pool::mode() const noexcept { return impl_->mode; }

std::size_t atomic_wait_park_pool::parked_workers() const noexcept {
    std::size_t parked = 0;
    for (std::size_t i = 0; i < impl_->count; ++i) {
        parked += impl_->team[i].needs_wake.load(std::memory_order_acquire);
    }
    return parked;
}

void atomic_wait_park_pool::begin_round() {
    const control_guard guard(impl_->busy);
    if (impl_->hot.exchange(true, std::memory_order_relaxed)) {
        throw std::logic_error("round already active");
    }
    impl_->run(nullptr, nullptr);
}

void atomic_wait_park_pool::dispatch_erased(void* context, callback invoke) {
    const control_guard guard(impl_->busy);
    impl_->run(context, invoke);
}

void atomic_wait_park_pool::end_round() {
    const control_guard guard(impl_->busy);
    if (!impl_->hot.exchange(false, std::memory_order_relaxed)) {
        throw std::logic_error("no active round");
    }
    impl_->wait_for_parking();
}

} // namespace adl
