#pragma once

#include <symshape/dim.hpp>

#include <optional>
#include <span>

namespace symshape {

inline constexpr std::size_t max_rank = 8;
using ShapeView = std::span<const Dim>;

class ResolvedShape {
public:
    std::span<const Int> extents() const noexcept { return {dims_.data(), rank_}; }
    Result<std::uint64_t> elements() const noexcept;

private:
    std::array<Int, max_rank> dims_{};
    std::size_t rank_{};
    friend class BroadcastPlan;
    friend Result<ResolvedShape> resolve(ShapeView, Bindings) noexcept;
};

Result<ResolvedShape> resolve(ShapeView shape, Bindings values) noexcept;

enum class BroadcastRule { direct, check, select };

// A check validates compatibility while a select also decides which
// expression supplies the extent. Direct axes need only the candidate.
struct BroadcastAxis {
    Dim candidate;
    Dim other{1};
    BroadcastRule rule{BroadcastRule::direct};

    constexpr bool guarded() const noexcept { return rule != BroadcastRule::direct; }
    constexpr std::optional<Dim> inferred() const noexcept {
        if (rule == BroadcastRule::select) return std::nullopt;
        return candidate;
    }
};

class BroadcastPlan {
public:
    std::span<const BroadcastAxis> axes() const noexcept { return {axes_.data(), rank_}; }
    Result<ResolvedShape> resolve(Bindings values) const noexcept;

private:
    std::array<BroadcastAxis, max_rank> axes_{};
    std::size_t rank_{};
    friend Result<BroadcastPlan> broadcast(ShapeView, ShapeView) noexcept;
};

// The returned plan owns its expressions and can be reused for new bindings.
Result<BroadcastPlan> broadcast(ShapeView lhs, ShapeView rhs) noexcept;

} // namespace symshape
