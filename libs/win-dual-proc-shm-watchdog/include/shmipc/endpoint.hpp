#pragma once

#include "shmipc/ring.hpp"

#include <chrono>
#include <memory>
#include <string_view>

namespace shmipc {

enum class Role { Parent, Child };
enum class State : std::uint32_t { Init, Ready, Alive, PeerDead, Drained };

struct WatchdogOptions {
    std::chrono::milliseconds interval{2};
    std::chrono::milliseconds heartbeat_timeout{250};
    std::chrono::milliseconds startup_timeout{5000};
};

struct PeerSnapshot {
    std::uint32_t pid;
    std::uint64_t heartbeat;
    State state;
};

// Parent creates an exclusive name. Child attaches after the creator returns.
// One sending thread and one receiving thread may use an endpoint concurrently.
class Endpoint final {
public:
    using Duration = std::chrono::milliseconds;
    static constexpr auto forever = Duration::max();

    Endpoint(std::string_view name, Role role, WatchdogOptions options = {});
    ~Endpoint();
    Endpoint(const Endpoint&) = delete;
    Endpoint& operator=(const Endpoint&) = delete;

    [[nodiscard]] State state() const noexcept;
    [[nodiscard]] PeerSnapshot peer() const noexcept;
    [[nodiscard]] Status wait_ready(Duration timeout = forever) const noexcept;

    [[nodiscard]] Status try_send(std::span<const std::byte> payload) noexcept;
    [[nodiscard]] Status try_receive(std::span<std::byte> buffer, MessageInfo& info) noexcept;

    [[nodiscard]] Status send(std::span<const std::byte> payload,
                              Duration timeout = forever) noexcept;
    [[nodiscard]] Status receive(std::span<std::byte> buffer, MessageInfo& info,
                                 Duration timeout = forever) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace shmipc
