#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <system_error>

namespace split_reap {

enum class Lane { Foreground, Background };

struct QueueDepths {
    std::size_t foreground = 32;
    std::size_t background = 8;
};

struct IoToken {
    Lane lane{};
    std::uint64_t sequence{};  // Zero is reserved for rejected submissions.
    friend bool operator==(IoToken, IoToken) = default;
};

enum class SubmitStatus { Accepted, QueueFull, InvalidRequest };

struct Submission {
    SubmitStatus status = SubmitStatus::InvalidRequest;
    IoToken token{};

    explicit operator bool() const noexcept { return status == SubmitStatus::Accepted; }
};

struct IoCompletion {
    IoToken token{};
    std::size_t bytes{};
    std::error_code error{};
};

// Storage is borrowed and must remain immutable until the engine is destroyed.
// The optional hook runs on the lane's worker. An error skips the copy.
struct SimulatedDevice {
    std::span<const std::byte> storage;
    std::error_code (*before_read)(void* context, IoToken) noexcept = nullptr;
    void* context = nullptr;
};

namespace detail {
class Backend;
}

class SplitReapIoEngine {
public:
    static constexpr std::size_t max_depth = 65536;
    static constexpr std::size_t max_read_size = 0x7fff0000U;

    explicit SplitReapIoEngine(const std::filesystem::path& file, QueueDepths depths = {});
    explicit SplitReapIoEngine(SimulatedDevice device, QueueDepths depths = {});
    ~SplitReapIoEngine();

    SplitReapIoEngine(const SplitReapIoEngine&) = delete;
    SplitReapIoEngine& operator=(const SplitReapIoEngine&) = delete;

    // An accepted read owns the destination until reaped or the engine is destroyed.
    // Completed but unreaped requests still count against the lane's depth.
    [[nodiscard]] Submission submit(Lane lane, std::uint64_t offset, std::span<std::byte> destination);

    // Poll by default. An empty optional means that no packet arrived in time.
    [[nodiscard]] std::optional<IoCompletion> reap_foreground(std::chrono::milliseconds timeout = {});
    [[nodiscard]] std::optional<IoCompletion> reap_background(std::chrono::milliseconds timeout = {});

private:
    std::unique_ptr<detail::Backend> foreground_;
    std::unique_ptr<detail::Backend> background_;
};

} // namespace split_reap
