#include "detail.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace mxfp4 {
namespace {

std::size_t words_for(std::size_t columns) {
    return 1 + (columns - 1) / 64;
}

[[noreturn]] void too_large() {
    throw std::length_error("exact selection exceeds the DP memory limit");
}

} // namespace

void UpgradeSelector::Impl::prepare(std::uint64_t budget) {
    if (!bit_rows || budget <= dp.budget) return;
    const auto fits = [&](std::size_t columns, bool sparse) {
        auto remaining = max_dp_bytes;
        auto charge = [&](std::size_t rows, std::size_t width, std::size_t size) {
            if (rows > remaining / size / width) return false;
            remaining -= rows * width * size;
            return true;
        };
        return charge(value_rows, columns, sizeof(double)) &&
               charge(count_rows, columns, sizeof(std::size_t)) &&
               charge(bit_rows, words_for(columns), sizeof(std::uint64_t)) &&
               (!sparse || charge(1, columns, sizeof(std::uint64_t)));
    };

    // Sparse columns need an extra uint64_t each. When even twice the
    // number of possible subsets is smaller, skip the dense allocation.
    const auto units = budget / unit;
    const bool prefer_sparse = items.size() < 63 && units >= (std::uint64_t{2} << items.size());
    std::size_t columns = 0;
    Workspace next;
    if (!prefer_sparse && units < std::numeric_limits<std::size_t>::max() &&
        fits(static_cast<std::size_t>(units) + 1, false)) {
        columns = static_cast<std::size_t>(units) + 1;
    } else {
        if (!fits(1, true)) too_large();
        auto& grid = next.grid;
        grid.push_back(0);
        std::vector<std::uint64_t> merged;
        // Merge the old sums with a shifted copy, clipping before addition
        // so costs near UINT64_MAX cannot wrap around.
        for (std::size_t i = 0; i < items.size(); ++i) {
            const auto cost = items[i].delta_bytes;
            if (!layers[layer_of[i]].cap || cost > budget) continue;
            merged.clear();
            std::size_t a = 0, b = 0;
            while (a < grid.size() || (b < grid.size() && grid[b] <= budget - cost)) {
                const bool shifted = b < grid.size() && grid[b] <= budget - cost;
                if (a == grid.size() || (shifted && grid[b] + cost < grid[a])) {
                    merged.push_back(grid[b++] + cost);
                } else {
                    if (shifted && grid[b] + cost == grid[a]) ++b;
                    merged.push_back(grid[a++]);
                }
                if (!fits(merged.size(), true)) too_large();
            }
            grid.swap(merged);
        }
        columns = grid.size();
        std::vector<std::uint64_t>(grid).swap(grid);
    }
    next.values.resize(value_rows * columns);
    next.decisions.resize(bit_rows * words_for(columns));
    next.counts.resize(count_rows * columns);
    next.budget = budget;
    dp = std::move(next);
}

void UpgradeSelector::Impl::exact(std::uint64_t budget) {
    prepare(budget);
    const auto& grid = dp.grid;
    const auto columns = grid.empty() ? static_cast<std::size_t>(budget / unit) + 1 :
        static_cast<std::size_t>(std::upper_bound(grid.begin(), grid.end(), budget) - grid.begin());
    const auto words = words_for(columns);
    auto* const values = dp.values.data();
    std::fill_n(values, columns, -1.0);
    values[0] = 0.0;
    std::fill_n(dp.decisions.data(), bit_rows * words, std::uint64_t{0});

    // Both column and count transitions run backwards. For an uncapped
    // layer, the last row admits further upgrades without increasing count.
    auto update = [&](std::size_t item, std::size_t to, std::size_t from, std::size_t bit_row) {
        const auto cost = items[item].delta_bytes;
        const double gain = estimates[item].gain;
        auto* const dest = values + to * columns;
        const auto* const src = values + from * columns;
        auto* const bits = dp.decisions.data() + bit_row * words;
        const auto relax = [&](std::size_t col, std::size_t prev) {
            const auto prior = src[prev];
            if (prior >= 0 && prior + gain > dest[col]) {
                dest[col] = prior + gain;
                bits[col / 64] |= std::uint64_t{1} << (col % 64);
            }
        };
        if (grid.empty()) {
            const auto step = static_cast<std::size_t>(cost / unit);
            for (auto col = columns; col-- > step;) relax(col, col - step);
        } else {
            std::size_t prev = columns - 1;
            for (auto col = columns; col-- > 0 && grid[col] >= cost;) {
                const auto target = grid[col] - cost;
                while (grid[prev] > target) --prev;
                if (grid[prev] == target) relax(col, prev);
            }
        }
    };

    for (const auto& layer : layers) {
        const auto last = layer.last_count();
        std::fill_n(values + columns, last * columns, -1.0);
        for (auto i = layer.begin; i < layer.end; ++i) {
            if (items[i].delta_bytes > budget) continue;
            const auto row = layer.first_bit_row + (i - layer.begin) * layer.transitions();
            if (layer.saturated()) update(i, last, last, row + last);
            for (auto k = std::min(last, i - layer.begin + 1); k > 0; --k) {
                update(i, k, k - 1, row + k - 1);
            }
        }
        // Collapse to one best feasible prefix per exact spend. Save the
        // winning count at each boundary for the reverse pass.
        if (!last) continue;
        for (std::size_t col = 0; col < columns; ++col) {
            auto best = layer.floor;
            for (auto k = best + 1; k <= last; ++k) {
                if (values[k * columns + col] > values[best * columns + col]) best = k;
            }
            dp.counts[layer.count_row * columns + col] = best;
            values[col] = values[best * columns + col];
        }
    }

    auto col = static_cast<std::size_t>(std::max_element(values, values + columns) - values);
    const auto taken = [&](std::size_t row) {
        return (dp.decisions[row * words + col / 64] >> (col % 64)) & 1U;
    };
    for (auto it = layers.rbegin(); it != layers.rend(); ++it) {
        const auto& layer = *it;
        const auto last = layer.last_count();
        auto k = last ? dp.counts[layer.count_row * columns + col] : 0;
        for (auto i = layer.end; i-- > layer.begin;) {
            const auto row = layer.first_bit_row + (i - layer.begin) * layer.transitions();
            // The count-increasing transition ran last, so it wins if both
            // transitions improved the saturated state for the same item.
            if (k && taken(row + k - 1)) {
                --k;
            } else if (!(k == last && layer.saturated() && taken(row + last))) {
                continue;
            }
            picked[i] = 1;
            const auto cost = items[i].delta_bytes;
            if (grid.empty()) {
                col -= static_cast<std::size_t>(cost / unit);
            } else {
                col = static_cast<std::size_t>(
                    std::lower_bound(grid.begin(), grid.end(), grid[col] - cost) - grid.begin());
            }
        }
    }
}

} // namespace mxfp4
