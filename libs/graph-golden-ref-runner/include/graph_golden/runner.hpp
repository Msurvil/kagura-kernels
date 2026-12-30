#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace graph_golden {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
using Id = std::size_t;
inline constexpr Id npos = (std::numeric_limits<Id>::max)();

// Distance in binary32 steps for finite values, with one rank for both zeros.
constexpr std::uint32_t ulp_distance(float a, float b) noexcept {
    const auto rank = [](float value) constexpr {
        constexpr std::uint32_t sign = 0x80000000u;
        const auto bits = std::bit_cast<std::uint32_t>(value);
        return (bits & sign) ? sign - (bits ^ sign) : sign + bits;
    };
    const auto x = rank(a), y = rank(b);
    return x < y ? y - x : x - y;
}

// All three inclusive limits must hold for each finite output tensor.
struct Tolerance {
    std::uint32_t max_ulps = 0;
    double max_abs = 0;
    double min_cosine = 1;
};

struct Report {
    bool passed = false;
    std::uint32_t max_ulps = 0;
    double max_abs = 0;
    double cosine = 1;
    Id worst_ulps = 0;  // First lane attaining the maximum ULP distance.
    Id worst_abs = 0;   // First lane attaining the maximum absolute error.
    Id first_failure = npos;  // No lane index for a cosine-only failure.
    Id first_nonfinite = npos;
};

[[nodiscard]] Report compare(std::span<const float> reference, std::span<const float> candidate,
                             Tolerance limits = {});

enum class Op { constant, add, sub, mul, relu, mul_add, add_relu, mul_add_relu };
enum class Fusion { none, enabled };

struct Node {
    Op op = Op::constant;
    std::array<Id, 3> args{};
    float value = 0;

    static constexpr Node constant(float value) { return {Op::constant, {}, value}; }
};

// Input IDs precede node IDs. Node i defines input_count + i.
struct Graph {
    Id input_count = 0;
    std::vector<Node> nodes;
    std::vector<Id> outputs;
};

// Views borrow the program, inputs and workspace until the next workspace write.
class Outputs {
public:
    [[nodiscard]] std::size_t size() const noexcept { return ids_.size(); }
    [[nodiscard]] std::span<const float> operator[](std::size_t index) const;

private:
    friend class Program;
    Outputs(std::span<const Id> ids, std::size_t width, std::span<const float> inputs,
            std::span<const float> workspace)
        : ids_(ids), width_(width), inputs_(inputs), workspace_(workspace) {}

    std::span<const Id> ids_;
    std::size_t width_;
    std::span<const float> inputs_, workspace_;
};

class Program {
public:
    explicit Program(const Graph& graph, Fusion fusion = Fusion::none);

    [[nodiscard]] Id input_count() const noexcept { return input_count_; }
    [[nodiscard]] Id output_count() const noexcept { return outputs_.size(); }
    [[nodiscard]] Id instruction_count() const noexcept { return steps_.size(); }
    // All workspace sizes count floats. Inputs are packed one tensor at a time.
    [[nodiscard]] std::size_t workspace_size(std::size_t width) const;
    [[nodiscard]] Outputs evaluate(std::size_t width, std::span<const float> inputs,
                                   std::span<float> workspace) const &;
    Outputs evaluate(std::size_t, std::span<const float>, std::span<float>) const && = delete;

private:
    struct Step { Node node; Id slot; };
    Id input_count_;
    Id slots_ = 0;
    std::vector<Step> steps_;
    std::vector<Id> outputs_;
};

[[nodiscard]] std::size_t workspace_size(const Program& reference, const Program& candidate,
                                         std::size_t width);

// Compare outputs by position, writing every report even if an earlier one failed.
[[nodiscard]] bool check(const Program& reference, const Program& candidate, std::size_t width,
                         std::span<const float> inputs, std::span<float> workspace,
                         std::span<Report> reports, Tolerance limits = {});

} // namespace graph_golden
