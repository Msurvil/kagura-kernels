#include "region.hpp"

#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

namespace shmipc {
namespace {

using Clock = std::chrono::steady_clock;
using Duration = Endpoint::Duration;

bool expired(Clock::time_point start, Duration timeout) noexcept {
    return timeout != Endpoint::forever &&
        std::chrono::duration_cast<Duration>(Clock::now() - start) >= timeout;
}

template<class Attempt>
Status wait_for(Attempt attempt, Status retry, Duration timeout) noexcept {
    const auto start = timeout == Endpoint::forever ? Clock::time_point{} : Clock::now();
    unsigned spins = 0;
    for (;;) {
        const auto status = attempt();
        if (status != retry && status != Status::NotReady) {
            return status;
        }
        if (expired(start, timeout)) {
            return Status::TimedOut;
        }
        // A brief spin keeps the common hand-off off the scheduler.
        if (++spins == 256) {
            spins = 0;
            std::this_thread::yield();
        } else {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
            _mm_pause();
#elif defined(__i386__) || defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
    }
}

Status connection(State state) noexcept {
    if (state >= State::PeerDead) {
        return Status::PeerDisconnected;
    }
    return state == State::Alive ? Status::Ok : Status::NotReady;
}

} // namespace

struct Endpoint::Impl {
    detail::Region region;
    detail::PeerWatchdog& local;
    detail::PeerWatchdog& remote;
    RequestRing& outgoing;
    ResponseRing& incoming;
    const WatchdogOptions options;
    std::mutex mutex;
    std::condition_variable wake;
    bool stopping = false;
    std::thread monitor;

    Impl(std::string_view name, Role role, WatchdogOptions settings)
        : region(name, role),
          local(role == Role::Parent ? region.layout().parent : region.layout().child),
          remote(role == Role::Parent ? region.layout().child : region.layout().parent),
          outgoing(role == Role::Parent ? region.layout().requests : region.layout().responses),
          incoming(role == Role::Parent ? region.layout().responses : region.layout().requests),
          options(settings) {
        if (role == Role::Child) {
            const auto state = remote.state.load(std::memory_order_acquire);
            if (state == State::Init || state >= State::PeerDead) {
                throw std::runtime_error("Parent unavailable");
            }
        }
        std::uint32_t vacant = 0;
        if (!local.pid.compare_exchange_strong(vacant, detail::process_id())) {
            throw std::runtime_error("Endpoint already claimed");
        }
        local.heartbeat.store(1, std::memory_order_relaxed);
        local.state.store(State::Ready, std::memory_order_release);
        try {
            monitor = std::thread(&Impl::watch, this);
        } catch (...) {
            local.state.store(State::PeerDead, std::memory_order_release);
            throw;
        }
    }

    ~Impl() {
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        wake.notify_one();
        monitor.join();
        local.state.store(State::Drained, std::memory_order_release);
        region.unlink_name();
    }

    void watch() noexcept {
        const auto started = Clock::now();
        auto last_change = started;
        std::uint64_t observed = 0;
        for (;;) {
            local.heartbeat.fetch_add(1, std::memory_order_release);
            const auto state = remote.state.load(std::memory_order_acquire);
            if (state >= State::PeerDead) {
                break;
            }
            if (state == State::Init) {
                if (expired(started, options.startup_timeout)) {
                    break;
                }
            } else {
                const auto epoch = remote.heartbeat.load(std::memory_order_acquire);
                if (observed != epoch) {
                    last_change = Clock::now();
                    observed = epoch;
                }
                const auto pid = remote.pid.load(std::memory_order_relaxed);
                if (!detail::process_alive(pid) || expired(last_change, options.heartbeat_timeout)) {
                    break;
                }
                if (local.state.load(std::memory_order_relaxed) == State::Ready) {
                    local.state.store(State::Alive, std::memory_order_release);
                }
            }
            std::unique_lock lock(mutex);
            if (wake.wait_for(lock, options.interval, [this] { return stopping; })) {
                return;
            }
        }
        local.state.store(State::PeerDead, std::memory_order_release);
        region.unlink_name();
    }
};

Endpoint::Endpoint(std::string_view name, Role role, WatchdogOptions options) {
    if ((role != Role::Parent && role != Role::Child) || options.interval <= Duration::zero()
        || options.heartbeat_timeout <= options.interval || options.startup_timeout <= Duration::zero()) {
        throw std::invalid_argument("Invalid role or watchdog timing");
    }
    impl_ = std::make_unique<Impl>(name, role, options);
}

Endpoint::~Endpoint() = default;

State Endpoint::state() const noexcept {
    return impl_->local.state.load(std::memory_order_acquire);
}

PeerSnapshot Endpoint::peer() const noexcept {
    const auto& remote = impl_->remote;
    const auto state = remote.state.load(std::memory_order_acquire);
    return {remote.pid.load(std::memory_order_relaxed),
            remote.heartbeat.load(std::memory_order_acquire), state};
}

Status Endpoint::wait_ready(Duration timeout) const noexcept {
    return wait_for([this] { return connection(state()); }, Status::NotReady, timeout);
}

Status Endpoint::try_send(std::span<const std::byte> payload) noexcept {
    if (payload.size() > RequestRing::payload_bytes) {
        return Status::PayloadTooLarge;
    }
    const auto status = connection(state());
    return status == Status::Ok ? impl_->outgoing.try_push(payload) : status;
}

Status Endpoint::try_receive(std::span<std::byte> buffer, MessageInfo& info) noexcept {
    const auto current = state();
    if (current == State::Drained) {
        return Status::PeerDisconnected;
    }
    if (current < State::Alive) {
        return Status::NotReady;
    }
    // Acquire the terminal state before checking the ring for a final publication.
    const auto status = impl_->incoming.try_pop(buffer, info);
    if (status == Status::Empty && current == State::PeerDead) {
        impl_->local.state.store(State::Drained, std::memory_order_release);
        return Status::PeerDisconnected;
    }
    return status;
}

Status Endpoint::send(std::span<const std::byte> payload, Duration timeout) noexcept {
    return wait_for([&] { return try_send(payload); }, Status::Full, timeout);
}

Status Endpoint::receive(std::span<std::byte> buffer, MessageInfo& info, Duration timeout) noexcept {
    return wait_for([&] { return try_receive(buffer, info); }, Status::Empty, timeout);
}

} // namespace shmipc
