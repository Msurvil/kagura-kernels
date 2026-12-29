#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace numa_alloc {

struct BufferPolicy {
    bool PreferLargePages = false;
    bool LockInRam = false;
    std::optional<std::uint32_t> PreferredNumaNode = std::nullopt;
    std::size_t Alignment = 64;
};

// Several requests can fail independently during the same allocation.
enum class FallbackReason : std::uint8_t {
    None = 0,
    LargePagesUnavailable = 1 << 0,
    LargePageLockFailed = 1 << 1,
    MappingFailed = 1 << 2,
    LockFailed = 1 << 3,
    NumaPreferenceFailed = 1 << 4
};

[[nodiscard]] constexpr FallbackReason operator|(FallbackReason a, FallbackReason b) noexcept {
    return static_cast<FallbackReason>(static_cast<unsigned>(a) | static_cast<unsigned>(b));
}

[[nodiscard]] constexpr bool has_reason(FallbackReason reasons, FallbackReason flag) noexcept {
    return (static_cast<unsigned>(reasons) & static_cast<unsigned>(flag)) != 0;
}

class PortableAlignedBuffer final {
public:
    static constexpr std::size_t large_page_size = 2 * 1024 * 1024;

    PortableAlignedBuffer() noexcept = default;
    explicit PortableAlignedBuffer(std::size_t bytes, BufferPolicy policy = {});
    ~PortableAlignedBuffer();

    PortableAlignedBuffer(const PortableAlignedBuffer&) = delete;
    PortableAlignedBuffer& operator=(const PortableAlignedBuffer&) = delete;
    PortableAlignedBuffer(PortableAlignedBuffer&& other) noexcept;
    PortableAlignedBuffer& operator=(PortableAlignedBuffer&& other) noexcept;

    [[nodiscard]] std::byte* data() noexcept { return state_.data; }
    [[nodiscard]] const std::byte* data() const noexcept { return state_.data; }
    [[nodiscard]] std::size_t size() const noexcept { return state_.size; }
    [[nodiscard]] bool empty() const noexcept { return size() == 0; }
    [[nodiscard]] std::span<std::byte> bytes() noexcept { return {data(), size()}; }
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept { return {data(), size()}; }

    [[nodiscard]] bool is_large_page() const noexcept { return state_.large; }
    [[nodiscard]] bool is_locked() const noexcept { return state_.locked; }
    [[nodiscard]] bool numa_preference_applied() const noexcept { return state_.numa; }
    [[nodiscard]] std::size_t actual_alignment() const noexcept;
    [[nodiscard]] FallbackReason fallback_reason() const noexcept { return state_.reasons; }

    [[nodiscard]] static std::size_t system_page_size() noexcept;
    // Write back the original values. Requires exclusive access to the bytes.
    void prefault_pages() noexcept;
    void prefault_pages(std::size_t stride);

private:
    struct State {
        void* base = nullptr;
        std::size_t extent = 0;
        std::byte* data = nullptr;
        std::size_t size = 0;
        bool large = false;
        bool locked = false;
        bool numa = false;
        FallbackReason reasons = FallbackReason::None;
    };
    State state_{};

    void release() noexcept;
};

} // namespace numa_alloc
