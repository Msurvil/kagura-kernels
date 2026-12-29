#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace route_drift {

inline constexpr std::size_t max_k = 32;
using Expert = std::uint32_t;

enum class Backend { automatic, scalar, avx2 };
[[nodiscard]] bool avx2_available() noexcept;
[[nodiscard]] Backend resolve_backend(Backend requested);

// IDs are in rank order. The constructor normalizes the supplied gate masses.
// Default construction reserves an empty output slot for select_routes.
class Route {
public:
    Route() = default;
    Route(std::span<const Expert> ids, std::span<const double> masses, double margin);

    [[nodiscard]] std::size_t size() const noexcept { return count_; }
    [[nodiscard]] std::span<const Expert> ids() const noexcept { return {ids_.data(), count_}; }
    [[nodiscard]] std::span<const double> weights() const noexcept { return {weights_.data(), count_}; }
    [[nodiscard]] double margin() const noexcept { return margin_; }

private:
    std::array<Expert, max_k> ids_{};
    std::array<double, max_k> weights_{};
    std::size_t count_{};
    double margin_{};

    friend void select_routes(std::span<const float>, std::size_t, std::size_t,
                              std::span<Route>, Backend);
};

// Dense row-major logits. Each row must have at least K+1 finite scores.
// Equal logits favor the lower column index. Output spans have one slot per row.
void select_routes(std::span<const float> logits, std::size_t experts, std::size_t k,
                   std::span<Route> output, Backend backend = Backend::automatic);
void batch_margins(std::span<const float> logits, std::size_t experts, std::size_t k,
                   std::span<double> output, Backend backend = Backend::automatic);
void batch_jaccard(std::span<const Route> baseline, std::span<const Route> quantized,
                   std::span<double> output, Backend backend = Backend::automatic);

} // namespace route_drift
