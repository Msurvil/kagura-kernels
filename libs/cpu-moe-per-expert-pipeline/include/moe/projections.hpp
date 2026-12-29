#pragma once

#include "moe/scheduler.hpp"

#include <array>
#include <span>

namespace moe {

struct Shape {
    std::uint32_t tokens;
    std::uint32_t hidden;
    std::uint32_t output;
    std::uint32_t p1_rows;
    std::uint32_t p2_rows;
};

// All matrices are contiguous, row major. Each expert may have a different
// input width D. Storage is borrowed and writable ranges must be disjoint.
struct ExpertView {
    std::uint32_t input_width;
    std::span<const float> input; // M x D
    std::span<const float> gate;  // H x D
    std::span<const float> up;    // H x D
    std::span<const float> down;  // O x H
    std::span<float> hidden;      // M x H
    std::span<float> output;      // M x O
};

class Projections {
public:
    // Copies the descriptors. The caller owns the underlying matrices.
    Projections(Shape shape, std::span<const ExpertView> views);

    Work work() & noexcept;
    bool uses_avx2() const noexcept;

private:
    using Dot = float (*)(const float*, const float*, std::uint32_t) noexcept;
    Shape shape_;
    Batch batch_{};
    std::array<ExpertView, max_experts> views_{};
    Dot dot_;

    static void gate_up(void* context, Tile tile) noexcept;
    static void down(void* context, Tile tile) noexcept;
};

} // namespace moe
