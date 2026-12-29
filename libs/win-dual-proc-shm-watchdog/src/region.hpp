#pragma once

#include "shmipc/endpoint.hpp"

#include <string>
#include <type_traits>

namespace shmipc::detail {

struct alignas(cache_line) PeerWatchdog {
    std::atomic<std::uint32_t> pid{0};
    std::atomic<std::uint64_t> heartbeat{0};
    std::atomic<State> state{State::Init};
};

static_assert(std::atomic<std::uint32_t>::is_always_lock_free);
static_assert(std::atomic<State>::is_always_lock_free);
static_assert(sizeof(PeerWatchdog) == cache_line);

struct SharedLayout {
    // Publish the format only once construction of the entire mapping is complete.
    static constexpr std::uint64_t format = 0x53484d4950430001ULL;
    std::atomic<std::uint64_t> signature{0};
    std::atomic<std::uint32_t> unlinked{0};
    PeerWatchdog parent;
    PeerWatchdog child;
    RequestRing requests;
    ResponseRing responses;
};
static_assert(std::is_trivially_destructible_v<SharedLayout>);

class Region {
public:
    Region(std::string_view name, Role role);
    ~Region();
    Region(const Region&) = delete;
    Region& operator=(const Region&) = delete;

    SharedLayout& layout() noexcept { return *view_; }
    void unlink_name() noexcept;

private:
    void* map();
    void unmap() noexcept;

#ifdef _WIN32
    void* mapping_{};
#endif
    std::string name_;
    SharedLayout* view_{};
    bool creator_;
};

std::uint32_t process_id() noexcept;
bool process_alive(std::uint32_t pid) noexcept;

} // namespace shmipc::detail
