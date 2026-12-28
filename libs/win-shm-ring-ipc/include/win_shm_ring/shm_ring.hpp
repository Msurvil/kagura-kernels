// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <type_traits>

namespace win_shm_ring {

inline constexpr std::uint32_t abi_magic = 0x31475253; // "SRG1" on little endian
inline constexpr std::uint32_t abi_version = 1;
inline constexpr std::size_t cache_line = 64;

enum class Mode : std::uint32_t { fixed = 1, framed = 2 };

struct Config {
    std::uint32_t capacity;  // power of two, in slots
    std::uint32_t slot_size; // bytes per slot
    Mode mode = Mode::fixed;

    bool operator==(const Config&) const = default;
};

// Native-endian wire layout. Only the creator constructs the header. A nonzero
// magic publishes all immutable metadata to peers opening the mapping.
struct alignas(cache_line) ControlHeader {
    std::atomic<std::uint32_t> magic{0};
    std::uint32_t version = abi_version;
    std::uint32_t capacity = 0;
    std::uint32_t slot_size = 0;
    Mode mode = Mode::fixed;
    std::uint32_t reserved = 0;
    std::uint64_t region_bytes = 0;
    std::byte metadata_pad[32]{};

    alignas(cache_line) std::atomic<std::uint64_t> head{0};
    std::byte head_pad[56]{};
    alignas(cache_line) std::atomic<std::uint64_t> tail{0};
    std::byte tail_pad[56]{};
    alignas(cache_line) std::atomic<std::uint32_t> closed{0};
    std::atomic<std::uint32_t> error{0};
    std::byte flags_pad[56]{};
};

static_assert(std::atomic<std::uint32_t>::is_always_lock_free);
static_assert(std::atomic<std::uint64_t>::is_always_lock_free);
static_assert(sizeof(std::atomic<std::uint32_t>) == 4);
static_assert(sizeof(std::atomic<std::uint64_t>) == 8);
static_assert(std::is_standard_layout_v<ControlHeader>);
static_assert(std::is_trivially_destructible_v<ControlHeader>);
static_assert(alignof(ControlHeader) == 64 && sizeof(ControlHeader) == 256);
static_assert(offsetof(ControlHeader, magic) == 0 && offsetof(ControlHeader, version) == 4);
static_assert(offsetof(ControlHeader, capacity) == 8 && offsetof(ControlHeader, slot_size) == 12);
static_assert(offsetof(ControlHeader, mode) == 16 && offsetof(ControlHeader, region_bytes) == 24);
static_assert(offsetof(ControlHeader, head) == 64 && offsetof(ControlHeader, tail) == 128);
static_assert(offsetof(ControlHeader, closed) == 192 && offsetof(ControlHeader, error) == 196);

namespace detail { class Endpoint; }

class ShmRegion {
public:
    // Named creation is exclusive. The POSIX creator unlinks on destruction.
    static ShmRegion create(std::string_view name, Config config);
    static ShmRegion open(std::string_view name);
    static ShmRegion anonymous(Config config);

    ~ShmRegion();
    ShmRegion(const ShmRegion&) = delete;
    ShmRegion& operator=(const ShmRegion&) = delete;
    ShmRegion(ShmRegion&& other) noexcept;
    ShmRegion& operator=(ShmRegion&& other) noexcept;

    [[nodiscard]] Config config() const noexcept { return config_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] const ControlHeader& header() const noexcept { return *header_; }

private:
    friend class detail::Endpoint;
    ShmRegion() = default;
    static ShmRegion make(std::string name, Config config);
    void swap(ShmRegion& other) noexcept;

    ControlHeader* header_ = nullptr;
    std::size_t size_ = 0;
    Config config_{};
#ifdef _WIN32
    void* handle_ = nullptr;
#else
    std::string owned_name_;
    std::int64_t creator_pid_ = 0;
#endif
};

enum class Status {
    ok, full, empty, closed, error, invalid_size, wrong_mode, buffer_too_small,
    timeout, cancelled
};

struct Result {
    Status status;
    // Fixed mode counts messages. Framed mode counts payload bytes, including
    // the required size on buffer_too_small. An empty frame is a success.
    std::size_t count = 0;
    explicit operator bool() const noexcept { return status == Status::ok; }
};

namespace detail {
class alignas(cache_line) Endpoint {
public:
    Endpoint(const Endpoint&) = delete;
    Endpoint& operator=(const Endpoint&) = delete;

    [[nodiscard]] bool is_closed() const noexcept;
    [[nodiscard]] std::uint32_t error_code() const noexcept;
    void fail(std::uint32_t code = 1) noexcept; // first nonzero error wins

protected:
    Endpoint(ShmRegion& region, bool producer);
    [[nodiscard]] std::size_t position() const noexcept;
    [[nodiscard]] std::size_t frame_slots(std::size_t length) const noexcept;

    ControlHeader* header_;
    std::byte* slots_;
    std::uint64_t cursor_;
    std::uint64_t remote_;
    std::size_t bytes_;
    Config config_;
    // Keep adjacent local endpoints on separate lines, with explicit padding
    // so alignment does not introduce an implicit tail gap on MSVC.
    [[maybe_unused]] std::byte padding_[cache_line - 2 * sizeof(void*) -
        2 * sizeof(std::uint64_t) - sizeof(std::size_t) - sizeof(Config)];
};
static_assert(sizeof(Endpoint) == cache_line);
} // namespace detail

// Endpoints borrow the mapping. Exactly one writer and one reader per ring.
class ShmRingProducer final : public detail::Endpoint {
public:
    explicit ShmRingProducer(ShmRegion& region) : Endpoint(region, true) {}

    [[nodiscard]] Result try_push(std::span<const std::byte> message) noexcept;
    [[nodiscard]] Result try_push_batch(std::span<const std::byte> messages) noexcept;
    [[nodiscard]] Result try_push_frame(std::span<const std::byte> payload) noexcept;
    [[nodiscard]] Result wait_push(std::span<const std::byte> message,
                                   std::chrono::nanoseconds timeout,
                                   std::stop_token stop = {}) noexcept;
    void close() noexcept;

private:
    Result available(std::size_t requested) noexcept;
    void publish(std::size_t count) noexcept;
    void copy_in(std::size_t offset, std::span<const std::byte> source) noexcept;
};

class ShmRingConsumer final : public detail::Endpoint {
public:
    explicit ShmRingConsumer(ShmRegion& region) : Endpoint(region, false) {}

    [[nodiscard]] Result try_pop(std::span<std::byte> message) noexcept;
    [[nodiscard]] Result try_pop_batch(std::span<std::byte> messages) noexcept;
    [[nodiscard]] Result try_pop_frame(std::span<std::byte> destination) noexcept;
    [[nodiscard]] Result wait_pop(std::span<std::byte> message,
                                  std::chrono::nanoseconds timeout,
                                  std::stop_token stop = {}) noexcept;

private:
    Result available(std::size_t requested) noexcept;
    void consume(std::size_t count) noexcept;
    void copy_out(std::size_t offset, std::span<std::byte> destination) const noexcept;
};

} // namespace win_shm_ring
