#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace rank_dp {

using Rank = std::uint32_t;
inline constexpr std::array<Rank, 6> ranks{0, 4, 8, 16, 32, 64};
using Errors = std::array<double, ranks.size()>;

struct Module {
    std::string name;
    std::uint64_t in_dim;
    std::uint64_t out_dim;
    Errors errors; // Residuals at each entry of ranks, in order.
    std::uint64_t bytes_per_parameter = 2;
};

struct Cost {
    std::uint64_t parameters = 0;
    std::uint64_t bytes = 0;
    bool operator==(const Cost&) const = default;
};

[[nodiscard]] Cost cost(const Module& module, Rank rank);

enum class Unit { parameters, bytes };
struct Budget {
    Unit unit;
    std::uint64_t limit;
};

struct Allocation {
    std::vector<Rank> ranks;
    Cost cost;
    double error = 0;
    bool operator==(const Allocation&) const = default;
};

// Owns the validated input and reusable solver scratch space. The caller owns
// each output, which can be reused across budgets and solvers.
class Allocator {
public:
    explicit Allocator(std::vector<Module> modules);
    [[nodiscard]] std::span<const Module> modules() const noexcept { return modules_; }

    void uniform(Budget budget, Allocation& out) const;
    void greedy(Budget budget, Allocation& out);
    void exact(Budget budget, Allocation& out);

    // Optional. Preallocate both DP rows and the reconstruction table.
    void prepare_exact(Budget budget);

private:
    struct Upgrade {
        double ratio;
        std::size_t module;
        std::size_t choice;
        std::uint64_t weight;
        bool operator<(const Upgrade& other) const noexcept;
    };
    struct Grid {
        std::uint64_t quantum;
        std::size_t width;
    };

    [[nodiscard]] Grid grid(Budget budget) const;
    void resize_dp(Grid grid);
    void summarize(Allocation& out) const;

    std::vector<Module> modules_;
    std::vector<Cost> per_rank_;
    Cost total_per_rank_;
    Allocation baseline_;
    std::vector<Upgrade> heap_;
    std::vector<double> previous_, current_;
    std::vector<std::uint8_t> trace_;
};

} // namespace rank_dp
