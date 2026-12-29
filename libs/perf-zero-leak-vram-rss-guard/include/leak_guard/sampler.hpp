#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace leak_guard {

struct ResourceSample {
    std::uint64_t rss_bytes{};
    std::uint64_t virtual_bytes{};
    std::uint64_t fd_count{};  // Process handles on Windows.
    std::optional<std::uint64_t> vram_bytes{};
    std::optional<std::uint64_t> close_wait_count{};
};

class Sampler {
public:
    virtual ~Sampler() = default;
    // An empty result indicates a failed read, never an all-zero observation.
    virtual std::optional<ResourceSample> sample() = 0;
};

struct Counter {
    using Read = std::optional<std::uint64_t> (*)(void*);
    Read read{};
    void* context{};
};

class ResourceSampler final : public Sampler {
public:
    explicit ResourceSampler(Counter vram = {}, Counter close_wait = {}) noexcept
        : vram_(vram), close_wait_(close_wait) {}

    std::optional<ResourceSample> sample() override;

private:
    Counter vram_;
    Counter close_wait_;
};

// The caller owns the trace. Exhaustion is a sampling failure.
class MockSampler final : public Sampler {
public:
    explicit MockSampler(std::span<const ResourceSample> trace) noexcept : trace_(trace) {}

    std::optional<ResourceSample> sample() noexcept override {
        if (cursor_ == trace_.size()) {
            return std::nullopt;
        }
        return trace_[cursor_++];
    }

    void reset() noexcept { cursor_ = 0; }
    std::size_t consumed() const noexcept { return cursor_; }

private:
    std::span<const ResourceSample> trace_;
    std::size_t cursor_{};
};

} // namespace leak_guard
