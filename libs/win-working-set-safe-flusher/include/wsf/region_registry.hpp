#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace wsf {

enum class RegionClass : std::uint8_t {
    HotComputePool,
    Tier2ExpertPool,
    ColdMappedFile,
    ScratchArena
};

[[nodiscard]] constexpr bool is_reclaimable(RegionClass kind) noexcept {
    return kind == RegionClass::ColdMappedFile || kind == RegionClass::ScratchArena;
}

// Throws if the operating system cannot provide its page size.
[[nodiscard]] std::size_t page_size();

class RegionRegistry;

class RegionId {
public:
    RegionId() = default;
    friend bool operator==(RegionId, RegionId) = default;

private:
    friend class RegionRegistry;
    const RegionRegistry* owner_ = nullptr;
    std::size_t slot_ = 0;
    std::uint64_t generation_ = 0;
};

struct RegionInfo {
    void* base;
    std::size_t bytes;
    RegionClass kind;
    std::uint64_t last_access;
};

// Owns metadata only. All calls and mapping lifetimes are serialized by the caller.
class RegionRegistry {
public:
    explicit RegionRegistry(std::size_t capacity);
    RegionRegistry(const RegionRegistry&) = delete;
    RegionRegistry& operator=(const RegionRegistry&) = delete;

    [[nodiscard]] std::optional<RegionId> add(void* base, std::size_t bytes,
                                              RegionClass kind, std::uint64_t epoch) noexcept;
    // Protected ranges are reserved for the lifetime of the registry.
    [[nodiscard]] bool remove(RegionId id) noexcept;
    [[nodiscard]] bool touch(RegionId id, std::uint64_t epoch) noexcept;
    [[nodiscard]] std::optional<RegionInfo> get(RegionId id) const noexcept;

    [[nodiscard]] std::size_t capacity() const noexcept { return slots_.size(); }
    [[nodiscard]] std::size_t size() const noexcept { return count_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    [[nodiscard]] std::size_t bytes(RegionClass kind) const noexcept;

private:
    friend class TargetedFlusher;
    enum class State { Pending, Cooled, Handled };
    struct Slot {
        RegionInfo info{};
        std::uint64_t generation = 0;
        State state = State::Pending;
    };

    [[nodiscard]] bool valid(RegionId id) const noexcept;

    const std::size_t page_bytes_;
    std::vector<Slot> slots_;
    std::array<std::size_t, 4> class_bytes_{};
    std::size_t count_ = 0;
    std::size_t bytes_ = 0;
    std::uint64_t epoch_ = 0;
};

} // namespace wsf
