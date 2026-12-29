#include <ddr5/pin_budget.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ddr5 {
namespace {

using Clock = std::chrono::steady_clock;

SystemProbe& system_probe() noexcept {
    static SystemProbe probe;
    return probe;
}

Bytes ceil_gib(double value) {
    if (!(value >= 0 && value < 0x1p34)) {
        throw std::invalid_argument("GiB watermark outside the byte counter range");
    }
    return static_cast<Bytes>(std::ceil(value * gib));
}

// Compute floor(total * ratio) for the exact binary64 input. Converting total
// to double first can round a budget up by a byte (or overflow at UINT64_MAX).
constexpr Bytes pin_limit(Bytes total, double ratio) noexcept {
    static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8);
    const Bytes bits = std::bit_cast<Bytes>(ratio);
    const auto exponent = static_cast<unsigned>((bits >> 52) & 0x7ff);
    const unsigned shift = 1023 + 52 - exponent; // Validated ratio in [0, 1].
    if (shift >= 128) {
        return 0; // Includes zero and all subnormals.
    }
    constexpr Bytes implicit_bit = Bytes{1} << 52;
    const Bytes significand = (bits & (implicit_bit - 1)) | implicit_bit;

    // Portable 64 x 53 bit product, split at bit 64. The middle sum fits
    // because the upper limb of the significand has at most 21 bits.
    constexpr Bytes mask = 0xffffffff;
    const Bytes a = total >> 32, b = total & mask;
    const Bytes c = significand >> 32, d = significand & mask;
    const Bytes middle = (b * d >> 32) + b * c + ((a * d) & mask);
    const Bytes high = a * c + (a * d >> 32) + (middle >> 32);
    if (shift >= 64) {
        return high >> (shift - 64);
    }
    const Bytes low = total * significand;
    return (high << (64 - shift)) | (low >> shift);
}

static_assert(pin_limit(0xffffffffffffffffULL, 1.0) == 0xffffffffffffffffULL);
static_assert(pin_limit(0xffffffffffffffffULL, 0.5) == 0x7fffffffffffffffULL);

} // namespace

namespace detail {

struct State {
    explicit State(Limits limits)
        : ratio(limits.max_pinned_ratio), margin(ceil_gib(limits.hysteresis_gib)),
          max_age(limits.max_sample_age) {
        if (!(ratio >= 0 && ratio <= 1) || max_age.count() < 0) {
            throw std::invalid_argument("invalid pin ratio or sample age");
        }
        counters.min_free_bytes = ceil_gib(limits.min_free_ram_gib);
    }

    std::mutex mutex;
    const double ratio;
    const Bytes margin;
    const std::chrono::milliseconds max_age;
    Clock::time_point sampled_at{};
    Stats counters{};

    bool expired() const noexcept {
        return max_age.count() != 0 &&
               std::chrono::duration_cast<std::chrono::milliseconds>(
                   Clock::now() - sampled_at) >= max_age;
    }

    Bytes live() const noexcept {
        return counters.pinned_bytes + counters.pageable_bytes;
    }

    // Charge all live leases against every sample, including promises whose
    // backing pages the OS has not seen yet. Never credit a release to the OS.
    Bytes ram_room() const noexcept {
        const auto available = counters.memory.available_bytes;
        if (available <= counters.min_free_bytes) {
            return 0;
        }
        const auto room = available - counters.min_free_bytes;
        return room > live() ? room - live() : 0;
    }

    void update_pressure() noexcept {
        const auto cap = counters.pin_limit_bytes;
        const auto pinned = counters.pinned_bytes;
        const auto room = ram_room();
        if (pinned >= cap || room == 0) {
            counters.under_pressure = true;
            return;
        }
        // A band wider than a whole budget can still recover at full headroom.
        const auto ram_cap = counters.memory.total_bytes - counters.min_free_bytes;
        if (cap - pinned >= std::min(margin, cap) && room >= std::min(margin, ram_cap)) {
            counters.under_pressure = false;
        }
    }

    Decision decide(Bytes bytes, bool require_ram) const noexcept {
        if (!bytes) {
            return {Tier::denied, Reason::invalid_size};
        }
        if (bytes > std::numeric_limits<Bytes>::max() - live()) {
            return {Tier::denied, Reason::accounting_overflow};
        }
        const auto fallback = require_ram ? Tier::denied : Tier::pageable;
        if (!counters.memory.valid()) {
            return {fallback, Reason::probe_failed};
        }
        if (expired()) {
            return {fallback, Reason::sample_expired};
        }
        if (bytes > ram_room()) {
            return {fallback, Reason::free_floor};
        }
        if (counters.pinned_bytes >= counters.pin_limit_bytes ||
            bytes > counters.pin_limit_bytes - counters.pinned_bytes) {
            return {Tier::pageable, Reason::pin_limit};
        }
        if (counters.under_pressure) {
            return {Tier::pageable, Reason::hysteresis};
        }
        return {Tier::pinned, Reason::none};
    }

    void charge(Tier tier, Bytes bytes) noexcept {
        if (tier == Tier::pinned) {
            counters.pinned_bytes += bytes;
            ++counters.pinned_leases;
        } else {
            counters.pageable_bytes += bytes;
            ++counters.pageable_leases;
        }
        update_pressure();
    }

    void release(Tier tier, Bytes bytes) noexcept {
        if (tier == Tier::pinned) {
            counters.pinned_bytes -= bytes;
            --counters.pinned_leases;
        } else {
            counters.pageable_bytes -= bytes;
            --counters.pageable_leases;
        }
        update_pressure();
    }
};

} // namespace detail

Watchdog::Watchdog(Limits limits) : Watchdog(system_probe(), limits) {}

Watchdog::Watchdog(MemoryProbe& probe, Limits limits)
    : probe_(probe), state_(std::make_shared<detail::State>(limits)) {
    (void)refresh();
}

bool Watchdog::refresh() noexcept {
    // Serialize pollers, but never hold the admission lock during OS I/O.
    const std::lock_guard poll(refresh_mutex_);
    const auto started = Clock::now();
    const auto sample = probe_.sample();
    const std::lock_guard lock(state_->mutex);
    state_->sampled_at = started;
    auto& stats = state_->counters;
    stats.memory = sample.valid() ? sample : MemorySample{};
    stats.pin_limit_bytes = pin_limit(stats.memory.total_bytes, state_->ratio);
    state_->update_pressure();
    return stats.memory.valid() && !state_->expired();
}

Stats Watchdog::stats() const noexcept {
    const std::lock_guard lock(state_->mutex);
    auto result = state_->counters;
    result.sample_valid = result.memory.valid() && !state_->expired();
    result.under_pressure |= !result.sample_valid;
    return result;
}

Decision Watchdog::check(Bytes bytes) const noexcept {
    const std::lock_guard lock(state_->mutex);
    return state_->decide(bytes, false);
}

Lease Watchdog::acquire(Bytes bytes) noexcept {
    return reserve(bytes, false);
}

Lease Watchdog::reserve(Bytes bytes, bool require_ram) noexcept {
    const std::lock_guard lock(state_->mutex);
    const Decision decision = state_->decide(bytes, require_ram);
    if (decision.tier == Tier::denied) {
        return Lease({}, 0, decision);
    }
    state_->charge(decision.tier, bytes);
    return Lease(state_, bytes, decision);
}

Lease::Lease(std::shared_ptr<detail::State> state, Bytes bytes, Decision decision) noexcept
    : state_(std::move(state)), bytes_(bytes), decision_(decision) {}

Lease::~Lease() { reset(); }

Lease::Lease(Lease&& other) noexcept
    : state_(std::move(other.state_)), bytes_(std::exchange(other.bytes_, 0)),
      decision_(std::exchange(other.decision_, Decision{})) {}

Lease& Lease::operator=(Lease&& other) noexcept {
    if (this != &other) {
        reset();
        state_ = std::move(other.state_);
        bytes_ = std::exchange(other.bytes_, 0);
        decision_ = std::exchange(other.decision_, Decision{});
    }
    return *this;
}

void Lease::downgrade() noexcept {
    if (decision_.tier == Tier::pinned) {
        const std::lock_guard lock(state_->mutex);
        // One transition: an intermediate release could clear the RAM latch.
        auto& stats = state_->counters;
        stats.pinned_bytes -= bytes_;
        --stats.pinned_leases;
        stats.pageable_bytes += bytes_;
        ++stats.pageable_leases;
        state_->update_pressure();
        decision_ = {Tier::pageable, Reason::lock_failed};
    }
}

void Lease::reset() noexcept {
    if (state_) {
        // Keep the mutex alive until after unlocking, even for the final owner.
        auto owner = std::move(state_);
        const std::lock_guard lock(owner->mutex);
        owner->release(decision_.tier, bytes_);
    }
    bytes_ = 0;
    decision_ = {};
}

} // namespace ddr5
