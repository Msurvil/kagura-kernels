#pragma once

#include "spin_park/spin_policy.hpp"

#include <concepts>
#include <functional>
#include <memory>

namespace spin_park {

class AdaptiveSpinParkController {
public:
    explicit AdaptiveSpinParkController(std::size_t workers, SpinConfig config = {});
    ~AdaptiveSpinParkController();

    AdaptiveSpinParkController(const AdaptiveSpinParkController&) = delete;
    AdaptiveSpinParkController& operator=(const AdaptiveSpinParkController&) = delete;

    // Synchronous, single producer. Workers share fn and own disjoint task indices.
    // A zero-task call is a no-op. No callable is copied into the pool.
    template<class Fn> requires std::invocable<Fn&, std::size_t>
    void dispatch_and_wait(std::size_t num_tasks, Fn&& fn) {
        if (num_tasks == 0) {
            return;
        }
        auto invoke = [&fn](std::size_t index) { std::invoke(fn, std::size_t{index}); };
        dispatch(num_tasks, &invoke, [](void* context, std::size_t index) {
            (*static_cast<decltype(invoke)*>(context))(index);
        });
    }

    // Producer operations, called between dispatches.
    void end_round();
    [[nodiscard]] ArrivalStats arrival_stats() const;

    // Concurrent snapshots. A registered waiter may still be checking the epoch.
    [[nodiscard]] std::uint32_t spin_budget_us() const noexcept;
    [[nodiscard]] std::size_t parked_workers() const noexcept;
    [[nodiscard]] std::size_t worker_count() const noexcept;
    [[nodiscard]] bool tpause_enabled() const noexcept;

private:
    using Callback = void (*)(void*, std::size_t);
    void dispatch(std::size_t count, void* context, Callback invoke);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace spin_park
