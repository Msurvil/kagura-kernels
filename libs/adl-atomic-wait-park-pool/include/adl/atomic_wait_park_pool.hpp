#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace adl {

struct spin_options {
    std::uint16_t iterations = 256;
    bool allow_waitpkg = true;
};

enum class spin_mode { disabled, pause, tpause, yield };

// Synchronous broadcast to a fixed team. Only one control call may be in
// progress at a time. Destruction requires that the caller has exclusive use.
class atomic_wait_park_pool final {
public:
    explicit atomic_wait_park_pool(std::size_t workers, spin_options options = {});
    ~atomic_wait_park_pool();

    atomic_wait_park_pool(const atomic_wait_park_pool&) = delete;
    atomic_wait_park_pool& operator=(const atomic_wait_park_pool&) = delete;

    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] spin_mode mode() const noexcept;

    // Counts workers registered for atomic wait, including the final recheck.
    // A diagnostic snapshot, not a synchronization barrier.
    [[nodiscard]] std::size_t parked_workers() const noexcept;

    // Warm the team. Each gap between dispatches has its own finite spin budget.
    void begin_round();

    // Invoke the same borrowed callable concurrently once per index [0, size()).
    // All callbacks finish before return or rethrow. Outside a round, also wait
    // for the entire team to register for parking.
    template<class F>
        requires std::invocable<F&, std::size_t>
    void dispatch(F&& fn) {
        auto task = [&fn](std::size_t index) { std::invoke(fn, std::size_t{index}); };
        dispatch_erased(&task, [](void* context, std::size_t index) {
            (*static_cast<decltype(task)*>(context))(index);
        });
    }

    // Stop spinning and wait for every worker to register for parking.
    void end_round();

private:
    using callback = void (*)(void*, std::size_t);
    void dispatch_erased(void* context, callback invoke);
    struct impl;
    std::unique_ptr<impl> impl_;
};

} // namespace adl
