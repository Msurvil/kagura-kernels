#pragma once

#include "gkca/grid.hpp"

#include <optional>

namespace gkca {

using Cost = std::uint32_t;

struct CoordinateDescent {
    std::span<std::uint8_t> visited; // Cleared at construction, then set to 1 on observation.
    std::uint32_t start = 0;
};

class Arm {
    friend class Search;
    std::uint64_t sum_ = 0;
    std::uint32_t pulls_ = 0;
    std::uint32_t cursor_ = 0;
    std::uint32_t step_ = 0;
};

struct Bandit {
    std::span<Arm> arms; // One arm per tile_m.
    std::uint32_t seed = 0;
    Cost exploration = 1; // In the same ticks as observations.
};

struct Winner {
    Schedule schedule;
    Cost cost;
    std::uint32_t evaluation; // One-based discovery time.
};

enum class Stop { running, budget, local_minimum, exhausted };

struct Result {
    std::optional<Winner> best;
    std::uint32_t evaluations = 0;
    Stop stop = Stop::running;
};

// A search exclusively borrows its workspace. The axes must remain unchanged.
class Search {
public:
    Search(Grid grid, std::uint32_t budget, CoordinateDescent policy);
    Search(Grid grid, std::uint32_t budget, Bandit policy);
    Search(const Search&) = delete;
    Search& operator=(const Search&) = delete;

    [[nodiscard]] Result result() const noexcept { return result_; }
    // Flat offset for scoring directly from an offline cost table.
    [[nodiscard]] std::optional<std::uint32_t> next_index() const noexcept;
    [[nodiscard]] std::optional<Schedule> next() const noexcept;

    // nullopt marks an infeasible schedule. Returns false after termination.
    bool observe(std::optional<Cost> cost) noexcept;

    template<class Evaluate>
    Result run(Evaluate&& evaluate) {
        while (auto schedule = next()) {
            observe(evaluate(*schedule));
        }
        return result_;
    }

private:
    void advance_coordinate() noexcept;
    void advance_bandit() noexcept;

    Grid grid_;
    std::uint32_t budget_;
    Result result_{};
    std::uint32_t pending_ = 0;
    std::uint32_t incumbent_ = 0;

    std::span<std::uint8_t> visited_;
    std::uint32_t line_start_ = 0;
    std::uint32_t axis_ = 0;
    std::uint32_t cursor_ = 0;
    std::uint32_t unchanged_ = 0;

    std::span<Arm> arms_;
    std::uint32_t first_row_ = 0;
    std::uint32_t row_step_ = 0;
    Cost exploration_ = 0;
};

} // namespace gkca
