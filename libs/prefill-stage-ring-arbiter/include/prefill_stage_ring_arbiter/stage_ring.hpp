#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <optional>
#include <thread>
#include <utility>

namespace prefill_stage_ring_arbiter {

enum class SlotState : std::uint8_t {
  Free,
  IoWriting,
  IoReady,
  H2dCopying,
  DeviceReady,
  Computing
};

struct SlotToken final {
  static constexpr std::uint32_t invalid_index = std::numeric_limits<std::uint32_t>::max();
  std::uint32_t index{invalid_index};
  std::uint64_t ticket{0};
  std::uint64_t generation{0};
  std::uint64_t epoch{0};

  [[nodiscard]] constexpr bool valid() const noexcept { return index != invalid_index; }
};

struct TelemetrySnapshot final {
  std::uint64_t io_starved{0};
  std::uint64_t h2d_stalled_on_slot_credit{0};
  std::uint64_t compute_starved_waiting_for_h2d{0};
  std::array<std::uint64_t, 17> occupancy_histogram{};
};

template <std::size_t N = 4>
class StageRing final {
  static_assert(N >= 2 && N <= 16, "StageRing capacity must be between 2 and 16");

  struct Slot final {
    std::atomic<SlotState> state{SlotState::Free};
    std::atomic<std::uint64_t> generation{0};
    std::atomic<bool> credit_published{true};
  };

  class OperationGuard final {
   public:
    explicit OperationGuard(StageRing& owner) noexcept : owner_(&owner), active_(owner.enter_operation()) {}
    OperationGuard(const OperationGuard&) = delete;
    OperationGuard& operator=(const OperationGuard&) = delete;
    ~OperationGuard() {
      if (active_) {
        owner_->active_operations_.fetch_sub(1, std::memory_order_release);
      }
    }
    [[nodiscard]] explicit operator bool() const noexcept { return active_; }

   private:
    StageRing* owner_;
    bool active_;
  };

 public:
  static constexpr std::size_t capacity = N;
  using token_type = SlotToken;

  StageRing() noexcept { reset_state(true); }
  StageRing(const StageRing&) = delete;
  StageRing& operator=(const StageRing&) = delete;

  [[nodiscard]] std::optional<SlotToken> try_acquire_io_slot() noexcept {
    OperationGuard guard(*this);
    if (!guard) {
      return std::nullopt;
    }

    auto ticket = io_ticket_.load(std::memory_order_relaxed);
    if (ticket == std::numeric_limits<std::uint64_t>::max()) {
      return std::nullopt;
    }
    const auto index = static_cast<std::size_t>(ticket % N);
    const auto generation = ticket / N;
    Slot& slot = slots_[index];
    SlotState expected_state = SlotState::Free;
    if (slot.generation.load(std::memory_order_acquire) != generation ||
        !slot.state.compare_exchange_strong(expected_state, SlotState::IoWriting,
                                            std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
      io_starved_.fetch_add(1, std::memory_order_relaxed);
      return std::nullopt;
    }
    bool published = true;
    if (!slot.credit_published.compare_exchange_strong(
            published, false, std::memory_order_acq_rel, std::memory_order_acquire) ||
        !try_decrement(free_credits_)) {
      slot.credit_published.store(true, std::memory_order_release);
      slot.state.store(SlotState::Free, std::memory_order_release);
      io_starved_.fetch_add(1, std::memory_order_relaxed);
      return std::nullopt;
    }

    auto expected_ticket = ticket;
    if (!io_ticket_.compare_exchange_strong(expected_ticket, ticket + 1,
                                            std::memory_order_relaxed,
                                            std::memory_order_relaxed)) {
      free_credits_.fetch_add(1, std::memory_order_release);
      slot.credit_published.store(true, std::memory_order_release);
      slot.state.store(SlotState::Free, std::memory_order_release);
      io_starved_.fetch_add(1, std::memory_order_relaxed);
      return std::nullopt;
    }

    record_occupancy_change(1);
    return SlotToken{static_cast<std::uint32_t>(index), ticket, generation,
                      flush_epoch_.load(std::memory_order_acquire)};
  }

  [[nodiscard]] std::optional<SlotToken> acquire_io_slot() noexcept { return try_acquire_io_slot(); }

  template <class Rep, class Period>
  [[nodiscard]] std::optional<SlotToken> acquire_io_slot_for(
      const std::chrono::duration<Rep, Period>& timeout) noexcept {
    return bounded_acquire(timeout, [this] { return try_acquire_io_slot(); });
  }

  [[nodiscard]] std::optional<SlotToken> acquire_io_slot_bounded(
      std::chrono::nanoseconds timeout) noexcept {
    return acquire_io_slot_for(timeout);
  }

  [[nodiscard]] bool mark_io_done(const SlotToken& token) noexcept {
    OperationGuard guard(*this);
    if (!guard || !token_matches(token, SlotState::IoWriting)) {
      return false;
    }
    SlotState expected = SlotState::IoWriting;
    if (!slots_[token.index].state.compare_exchange_strong(
            expected, SlotState::IoReady, std::memory_order_acq_rel,
            std::memory_order_acquire)) {
      return false;
    }
    io_ready_credits_.fetch_add(1, std::memory_order_release);
    slots_[token.index].credit_published.store(true, std::memory_order_release);
    return true;
  }

  [[nodiscard]] std::optional<SlotToken> try_acquire_h2d_slot() noexcept {
    OperationGuard guard(*this);
    if (!guard) {
      return std::nullopt;
    }

    auto ticket = h2d_ticket_.load(std::memory_order_relaxed);
    if (ticket == std::numeric_limits<std::uint64_t>::max()) {
      return std::nullopt;
    }
    const auto index = static_cast<std::size_t>(ticket % N);
    const auto generation = ticket / N;
    Slot& slot = slots_[index];
    SlotState expected_state = SlotState::IoReady;
    if (slot.generation.load(std::memory_order_acquire) != generation ||
        !slot.state.compare_exchange_strong(expected_state, SlotState::H2dCopying,
                                            std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
      h2d_stalled_on_slot_credit_.fetch_add(1, std::memory_order_relaxed);
      return std::nullopt;
    }
    bool published = true;
    if (!slot.credit_published.compare_exchange_strong(
            published, false, std::memory_order_acq_rel, std::memory_order_acquire) ||
        !try_decrement(io_ready_credits_)) {
      slot.credit_published.store(true, std::memory_order_release);
      slot.state.store(SlotState::IoReady, std::memory_order_release);
      h2d_stalled_on_slot_credit_.fetch_add(1, std::memory_order_relaxed);
      return std::nullopt;
    }

    auto expected_ticket = ticket;
    if (!h2d_ticket_.compare_exchange_strong(expected_ticket, ticket + 1,
                                             std::memory_order_relaxed,
                                             std::memory_order_relaxed)) {
      io_ready_credits_.fetch_add(1, std::memory_order_release);
      slot.credit_published.store(true, std::memory_order_release);
      slot.state.store(SlotState::IoReady, std::memory_order_release);
      h2d_stalled_on_slot_credit_.fetch_add(1, std::memory_order_relaxed);
      return std::nullopt;
    }
    return SlotToken{static_cast<std::uint32_t>(index), ticket, generation,
                      flush_epoch_.load(std::memory_order_acquire)};
  }

  [[nodiscard]] std::optional<SlotToken> acquire_h2d_slot() noexcept {
    return try_acquire_h2d_slot();
  }

  template <class Rep, class Period>
  [[nodiscard]] std::optional<SlotToken> acquire_h2d_slot_for(
      const std::chrono::duration<Rep, Period>& timeout) noexcept {
    return bounded_acquire(timeout, [this] { return try_acquire_h2d_slot(); });
  }

  [[nodiscard]] std::optional<SlotToken> acquire_h2d_slot_bounded(
      std::chrono::nanoseconds timeout) noexcept {
    return acquire_h2d_slot_for(timeout);
  }

  [[nodiscard]] bool mark_h2d_done(const SlotToken& token) noexcept {
    OperationGuard guard(*this);
    if (!guard || !token_matches(token, SlotState::H2dCopying)) {
      return false;
    }
    SlotState expected = SlotState::H2dCopying;
    if (!slots_[token.index].state.compare_exchange_strong(
            expected, SlotState::DeviceReady, std::memory_order_acq_rel,
            std::memory_order_acquire)) {
      return false;
    }
    device_ready_credits_.fetch_add(1, std::memory_order_release);
    slots_[token.index].credit_published.store(true, std::memory_order_release);
    return true;
  }

  [[nodiscard]] std::optional<SlotToken> try_acquire_compute_slot() noexcept {
    OperationGuard guard(*this);
    if (!guard) {
      return std::nullopt;
    }

    auto ticket = compute_ticket_.load(std::memory_order_relaxed);
    if (ticket == std::numeric_limits<std::uint64_t>::max()) {
      return std::nullopt;
    }
    const auto index = static_cast<std::size_t>(ticket % N);
    const auto generation = ticket / N;
    Slot& slot = slots_[index];
    SlotState expected_state = SlotState::DeviceReady;
    if (slot.generation.load(std::memory_order_acquire) != generation ||
        !slot.state.compare_exchange_strong(expected_state, SlotState::Computing,
                                            std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
      compute_starved_waiting_for_h2d_.fetch_add(1, std::memory_order_relaxed);
      return std::nullopt;
    }
    bool published = true;
    if (!slot.credit_published.compare_exchange_strong(
            published, false, std::memory_order_acq_rel, std::memory_order_acquire) ||
        !try_decrement(device_ready_credits_)) {
      slot.credit_published.store(true, std::memory_order_release);
      slot.state.store(SlotState::DeviceReady, std::memory_order_release);
      compute_starved_waiting_for_h2d_.fetch_add(1, std::memory_order_relaxed);
      return std::nullopt;
    }

    auto expected_ticket = ticket;
    if (!compute_ticket_.compare_exchange_strong(expected_ticket, ticket + 1,
                                                 std::memory_order_relaxed,
                                                 std::memory_order_relaxed)) {
      device_ready_credits_.fetch_add(1, std::memory_order_release);
      slot.credit_published.store(true, std::memory_order_release);
      slot.state.store(SlotState::DeviceReady, std::memory_order_release);
      compute_starved_waiting_for_h2d_.fetch_add(1, std::memory_order_relaxed);
      return std::nullopt;
    }
    return SlotToken{static_cast<std::uint32_t>(index), ticket, generation,
                      flush_epoch_.load(std::memory_order_acquire)};
  }

  [[nodiscard]] std::optional<SlotToken> acquire_compute_slot() noexcept {
    return try_acquire_compute_slot();
  }

  template <class Rep, class Period>
  [[nodiscard]] std::optional<SlotToken> acquire_compute_slot_for(
      const std::chrono::duration<Rep, Period>& timeout) noexcept {
    return bounded_acquire(timeout, [this] { return try_acquire_compute_slot(); });
  }

  [[nodiscard]] std::optional<SlotToken> acquire_compute_slot_bounded(
      std::chrono::nanoseconds timeout) noexcept {
    return acquire_compute_slot_for(timeout);
  }

  [[nodiscard]] bool release_compute_slot(const SlotToken& token) noexcept {
    OperationGuard guard(*this);
    if (!guard || !token_matches(token, SlotState::Computing)) {
      return false;
    }
    Slot& slot = slots_[token.index];
    const auto next_generation = token.generation + 1;
    SlotState expected = SlotState::Computing;
    if (!slot.state.compare_exchange_strong(expected, SlotState::Free,
                                            std::memory_order_release,
                                            std::memory_order_acquire)) {
      return false;
    }
    // The publication flag keeps a newly released slot from being claimed
    // until its generation and free credit are visible.
    slot.generation.store(next_generation, std::memory_order_release);
    free_credits_.fetch_add(1, std::memory_order_release);
    slot.credit_published.store(true, std::memory_order_release);
    record_occupancy_change(-1);
    return true;
  }

  void flush() noexcept {
    while (flush_lock_.test_and_set(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    flushing_.store(true, std::memory_order_release);
    while (active_operations_.load(std::memory_order_acquire) != 0) {
      std::this_thread::yield();
    }
    reset_state(false);
    flush_epoch_.fetch_add(1, std::memory_order_acq_rel);
    flushing_.store(false, std::memory_order_release);
    flush_lock_.clear(std::memory_order_release);
  }

  void drain() noexcept { flush(); }

  [[nodiscard]] SlotState slot_state(std::size_t index) const noexcept {
    if (index >= N) {
      return SlotState::Free;
    }
    return slots_[index].state.load(std::memory_order_acquire);
  }

  [[nodiscard]] std::uint32_t free_credits() const noexcept {
    return free_credits_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint32_t io_ready_credits() const noexcept {
    return io_ready_credits_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint32_t device_ready_credits() const noexcept {
    return device_ready_credits_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint32_t occupancy() const noexcept {
    return in_flight_.load(std::memory_order_acquire);
  }

  [[nodiscard]] TelemetrySnapshot telemetry() const noexcept {
    TelemetrySnapshot snapshot;
    snapshot.io_starved = io_starved_.load(std::memory_order_relaxed);
    snapshot.h2d_stalled_on_slot_credit =
        h2d_stalled_on_slot_credit_.load(std::memory_order_relaxed);
    snapshot.compute_starved_waiting_for_h2d =
        compute_starved_waiting_for_h2d_.load(std::memory_order_relaxed);
    for (std::size_t i = 0; i <= N; ++i) {
      snapshot.occupancy_histogram[i] =
          occupancy_histogram_[i].load(std::memory_order_relaxed);
    }
    return snapshot;
  }

  void reset_telemetry() noexcept {
    io_starved_.store(0, std::memory_order_relaxed);
    h2d_stalled_on_slot_credit_.store(0, std::memory_order_relaxed);
    compute_starved_waiting_for_h2d_.store(0, std::memory_order_relaxed);
    for (auto& bucket : occupancy_histogram_) {
      bucket.store(0, std::memory_order_relaxed);
    }
    occupancy_histogram_[0].store(1, std::memory_order_relaxed);
  }

 private:
  bool enter_operation() noexcept {
    if (flushing_.load(std::memory_order_acquire)) {
      return false;
    }
    active_operations_.fetch_add(1, std::memory_order_acq_rel);
    if (flushing_.load(std::memory_order_acquire)) {
      active_operations_.fetch_sub(1, std::memory_order_release);
      return false;
    }
    return true;
  }

  static bool try_decrement(std::atomic<std::uint32_t>& counter) noexcept {
    auto value = counter.load(std::memory_order_acquire);
    while (value != 0) {
      if (counter.compare_exchange_weak(value, value - 1,
                                        std::memory_order_acq_rel,
                                        std::memory_order_acquire)) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] bool token_matches(const SlotToken& token, SlotState expected) const noexcept {
    if (token.index >= N) {
      return false;
    }
    const Slot& slot = slots_[token.index];
    return token.epoch == flush_epoch_.load(std::memory_order_acquire) &&
           slot.generation.load(std::memory_order_acquire) == token.generation &&
           slot.state.load(std::memory_order_acquire) == expected;
  }

  void record_occupancy_change(int delta) noexcept {
    if (delta > 0) {
      const auto value = in_flight_.fetch_add(1, std::memory_order_relaxed) + 1;
      if (value <= N) {
        occupancy_histogram_[value].fetch_add(1, std::memory_order_relaxed);
      }
    } else {
      const auto value = in_flight_.fetch_sub(1, std::memory_order_relaxed) - 1;
      if (value <= N) {
        occupancy_histogram_[value].fetch_add(1, std::memory_order_relaxed);
      }
    }
  }

  template <class Rep, class Period, class Acquire>
  [[nodiscard]] std::optional<SlotToken> bounded_acquire(
      const std::chrono::duration<Rep, Period>& timeout, Acquire&& acquire) noexcept {
    using clock = std::chrono::steady_clock;
    const auto span = std::chrono::duration_cast<clock::duration>(timeout);
    if (span <= clock::duration::zero()) {
      return acquire();
    }
    const auto deadline = clock::now() + span;
    const auto epoch = flush_epoch_.load(std::memory_order_acquire);
    for (;;) {
      if (flush_epoch_.load(std::memory_order_acquire) != epoch ||
          flushing_.load(std::memory_order_acquire)) {
        return std::nullopt;
      }
      if (auto token = acquire()) {
        return token;
      }
      if (clock::now() >= deadline) {
        return std::nullopt;
      }
      std::this_thread::yield();
    }
  }

  void reset_state(bool initialize_telemetry) noexcept {
    for (auto& slot : slots_) {
      slot.generation.store(0, std::memory_order_relaxed);
      slot.credit_published.store(true, std::memory_order_relaxed);
      slot.state.store(SlotState::Free, std::memory_order_relaxed);
    }
    io_ticket_.store(0, std::memory_order_relaxed);
    h2d_ticket_.store(0, std::memory_order_relaxed);
    compute_ticket_.store(0, std::memory_order_relaxed);
    free_credits_.store(static_cast<std::uint32_t>(N), std::memory_order_relaxed);
    io_ready_credits_.store(0, std::memory_order_relaxed);
    device_ready_credits_.store(0, std::memory_order_relaxed);
    in_flight_.store(0, std::memory_order_relaxed);
    if (initialize_telemetry) {
      reset_telemetry();
    } else {
      occupancy_histogram_[0].fetch_add(1, std::memory_order_relaxed);
    }
  }

  std::array<Slot, N> slots_{};
  std::atomic<std::uint64_t> io_ticket_{0};
  std::atomic<std::uint64_t> h2d_ticket_{0};
  std::atomic<std::uint64_t> compute_ticket_{0};
  std::atomic<std::uint32_t> free_credits_{static_cast<std::uint32_t>(N)};
  std::atomic<std::uint32_t> io_ready_credits_{0};
  std::atomic<std::uint32_t> device_ready_credits_{0};
  std::atomic<std::uint32_t> in_flight_{0};
  std::array<std::atomic<std::uint64_t>, N + 1> occupancy_histogram_{};
  std::atomic<std::uint64_t> io_starved_{0};
  std::atomic<std::uint64_t> h2d_stalled_on_slot_credit_{0};
  std::atomic<std::uint64_t> compute_starved_waiting_for_h2d_{0};
  std::atomic<std::uint64_t> flush_epoch_{0};
  std::atomic<std::uint32_t> active_operations_{0};
  std::atomic<bool> flushing_{false};
  std::atomic_flag flush_lock_ = ATOMIC_FLAG_INIT;
};

}  // namespace prefill_stage_ring_arbiter
