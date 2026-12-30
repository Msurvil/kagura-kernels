#include "remat/planner.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace remat {
namespace {

constexpr Amount maximum = std::numeric_limits<Amount>::max();

template<class T>
void add_checked(T& total, T value, T times) {
    if (times != 0 && value > (std::numeric_limits<T>::max() - total) / times) {
        throw std::overflow_error("uncheckpointed schedule exceeds counter range");
    }
    total += value * times;
}

// Compare a/b and c/d exactly. Inverting the fractional remainders
// reverses their order and avoids overflowing a cross product.
int compare_ratio(Amount a, Amount b, Amount c, Amount d) noexcept {
    int sign = 1;
    for (;;) {
        if (a / b != c / d) {
            return a / b > c / d ? sign : -sign;
        }
        a %= b;
        c %= d;
        if (a == 0 || c == 0) {
            return a == c ? 0 : (a != 0 ? sign : -sign);
        }
        std::swap(a, b);
        std::swap(c, d);
        sign = -sign;
    }
}

}  // namespace

Planner::Planner(Graph graph) : graph_(graph) {
    const auto n = graph_.forward.size();
    for (Id i = 0; i < n; ++i) {
        const Node& node = graph_.forward[i];
        switch (node.kind) {
        case Kind::input:
            if (!node.inputs.empty()) {
                throw std::invalid_argument("external input has dependencies");
            }
            break;
        case Kind::operation:
        case Kind::pinned:
            break;
        default:
            throw std::invalid_argument("unknown node kind");
        }
        for (Id id : node.inputs) {
            if (id >= i) {
                throw std::invalid_argument("forward graph is not topologically ordered");
            }
        }
    }

    used_.resize(n);
    for (Backward step : graph_.backward) {
        for (Id id : step.needs) {
            if (id >= n) {
                throw std::invalid_argument("backward activation out of range");
            }
            used_[id] = 1;
        }
    }

    // Walk the maximal replay closure once. Inputs and required saves cut it.
    fixed_.resize(n);
    for (Id end = n; end != 0;) {
        const Id i = --end;
        const Node& node = graph_.forward[i];
        if (!used_[i] || node.kind == Kind::input) {
            continue;
        }
        if (node.kind == Kind::pinned || node.bytes == 0) {
            fixed_[i] = 1;
            continue;
        }
        candidates_.push_back(i);
        for (Id id : node.inputs) {
            used_[id] = 1;
        }
    }
    std::reverse(candidates_.begin(), candidates_.end());
    saved_ = fixed_;
    best_.resize(n);
    masks_.resize(n);
    location_.resize(n);
    release_.resize(candidates_.size());
    checkpoints_.reserve(n);
    check_bounds();
}

// Each bit denotes one independent backward scope. At a join, OR unions
// all consumers before a shared producer propagates its own dependencies.
std::size_t Planner::propagate(std::size_t first) noexcept {
    const auto count = std::min<std::size_t>(64, graph_.backward.size() - first);
    std::fill(masks_.begin(), masks_.end(), 0);
    for (std::size_t j = 0; j < count; ++j) {
        for (Id id : graph_.backward[first + j].needs) {
            masks_[id] |= Amount{1} << j;
        }
    }
    for (auto it = candidates_.rbegin(); it != candidates_.rend(); ++it) {
        const Id i = *it;
        if (masks_[i] != 0 && !saved_[i]) {
            for (Id id : graph_.forward[i].inputs) {
                masks_[id] |= masks_[i];
            }
        }
    }
    return count;
}

// Additional checkpoints only remove work. Verify the largest possible
// schedule once so the hot path can use ordinary unsigned arithmetic.
void Planner::check_bounds() {
    Amount cost = 0;
    std::size_t instructions = graph_.backward.size();
    std::size_t operands = 0;
    for (Backward step : graph_.backward) {
        add_checked(operands, step.needs.size(), std::size_t{1});
    }
    for (std::size_t first = 0; first < graph_.backward.size();) {
        first += propagate(first);
        for (Id i : candidates_) {
            const auto times = static_cast<std::size_t>(std::popcount(masks_[i]));
            add_checked(cost, graph_.forward[i].cost, static_cast<Amount>(times));
            add_checked(instructions, times, std::size_t{1});
            add_checked(operands, graph_.forward[i].inputs.size(), times);
        }
    }
}

Planner::Score Planner::evaluate() noexcept {
    Score score;
    for (std::size_t first = 0; first < graph_.backward.size();) {
        first += propagate(first);
        for (Id i : candidates_) {
            if (!saved_[i] && masks_[i] != 0) {
                const auto times = static_cast<std::size_t>(std::popcount(masks_[i]));
                score.cost += graph_.forward[i].cost * times;
                score.replays += times;
            }
        }
    }
    return score;
}

void Planner::exact(Amount budget, Amount& bytes) noexcept {
    Score best = evaluate();
    std::copy(saved_.begin(), saved_.end(), best_.begin());
    Amount current = bytes;
    // Binary counting in node order, skipping any block whose prefix
    // already exceeds the budget. No machine-word limit on the subset.
    for (;;) {
        bool advanced = false;
        for (Id i : candidates_) {
            const auto size = graph_.forward[i].bytes;
            if (saved_[i]) {
                saved_[i] = 0;
                current -= size;
            } else if (size <= budget - current) {
                saved_[i] = 1;
                current += size;
                advanced = true;
                break;
            }
        }
        if (!advanced) {
            break;
        }
        const Score score = evaluate();
        if (std::tie(score.cost, score.replays, current) <
            std::tie(best.cost, best.replays, bytes)) {
            best = score;
            bytes = current;
            std::copy(saved_.begin(), saved_.end(), best_.begin());
        }
    }
    std::copy(best_.begin(), best_.end(), saved_.begin());
}

void Planner::greedy(Amount budget, Amount& bytes) noexcept {
    Score current = evaluate();
    const Id end = graph_.forward.size();
    const Amount base = bytes;
    Id single = end;
    Score best_single = current;
    Amount single_bytes = base;
    while (current.replays != 0) {
        Id pick = end;
        Score next{};
        Amount gain = 0, removed = 0, weight = 1;
        for (Id i : candidates_) {
            const auto size = graph_.forward[i].bytes;
            if (saved_[i] || size > budget - bytes) {
                continue;
            }
            saved_[i] = 1;
            const Score trial = evaluate();
            saved_[i] = 0;
            if (bytes == base && std::tuple{trial.cost, trial.replays, base + size} <
                                     std::tie(best_single.cost, best_single.replays, single_bytes)) {
                single = i;
                best_single = trial;
                single_bytes = base + size;
            }
            const Amount work = current.cost - trial.cost;
            const Amount count = current.replays - trial.replays;
            const int order = compare_ratio(work, size, gain, weight);
            if (order > 0 || (order == 0 && compare_ratio(count, size, removed, weight) > 0)) {
                pick = i;
                next = trial;
                gain = work;
                removed = count;
                weight = size;
            }
        }
        if (pick == end) {
            break;
        }
        current = next;
        bytes += weight;
        saved_[pick] = 1;

        // A downstream save can hide earlier checkpoints. Reclaim their
        // budget without changing the current replay closure.
        std::fill(used_.begin(), used_.end(), 0);
        for (std::size_t first = 0; first < graph_.backward.size();) {
            first += propagate(first);
            for (Id i : candidates_) {
                if (masks_[i] != 0) {
                    used_[i] = 1;
                }
            }
        }
        for (Id i : candidates_) {
            if (saved_[i] && !used_[i]) {
                saved_[i] = 0;
                bytes -= graph_.forward[i].bytes;
            }
        }
    }

    // A high gain per byte can strand enough budget to miss a better single cut.
    if (single != end && std::tie(best_single.cost, best_single.replays, single_bytes) <
                             std::tie(current.cost, current.replays, bytes)) {
        std::copy(fixed_.begin(), fixed_.end(), saved_.begin());
        saved_[single] = 1;
        bytes = single_bytes;
    }
}

void Planner::finalize(Amount bytes, bool optimal) noexcept {
    for (Id i = 0; i < saved_.size(); ++i) {
        if (saved_[i]) {
            checkpoints_.push_back(i);
        }
    }
    plan_ = {true, optimal, bytes, 0, graph_.backward.size(), 0, checkpoints_};
    for (Backward step : graph_.backward) {
        plan_.operand_count += step.needs.size();
    }
    for (std::size_t first = 0; first < graph_.backward.size();) {
        first += propagate(first);
        for (Id i : candidates_) {
            if (!saved_[i]) {
                const auto times = static_cast<std::size_t>(std::popcount(masks_[i]));
                plan_.instruction_count += times;
                plan_.operand_count += times * graph_.forward[i].inputs.size();
                plan_.replay_cost += times * graph_.forward[i].cost;
            }
        }
    }
}

Selection Planner::select(Amount budget, std::size_t exact_limit) noexcept {
    checkpoints_.clear();
    plan_ = {};
    std::copy(fixed_.begin(), fixed_.end(), saved_.begin());
    Amount bytes = 0;
    for (Id i = 0; i < fixed_.size(); ++i) {
        if (fixed_[i]) {
            const auto size = graph_.forward[i].bytes;
            if (size > budget - bytes) {
                return plan_;
            }
            bytes += size;
        }
    }

    // Saving exactly the direct requests proves a zero-replay optimum.
    Amount direct = bytes;
    bool fits = true;
    for (Backward step : graph_.backward) {
        for (Id id : step.needs) {
            const auto& node = graph_.forward[id];
            if (!saved_[id] && node.kind == Kind::operation) {
                if (node.bytes > budget - direct) {
                    fits = false;
                    break;
                }
                direct += node.bytes;
                saved_[id] = 1;
            }
        }
        if (!fits) {
            break;
        }
    }
    if (fits) {
        finalize(direct, true);
    } else {
        std::copy(fixed_.begin(), fixed_.end(), saved_.begin());
        std::size_t eligible = 0;
        for (Id i : candidates_) {
            if (graph_.forward[i].bytes <= budget - bytes) {
                ++eligible;
            }
        }
        const bool exhaustive = eligible <= exact_limit;
        if (exhaustive) {
            exact(budget, bytes);
        } else {
            greedy(budget, bytes);
        }
        finalize(bytes, exhaustive);
    }
    return plan_;
}

Emission Planner::emit(std::span<Instruction> program, std::span<Value> operands) noexcept {
    if (!plan_.feasible || program.size() < plan_.instruction_count ||
        operands.size() < plan_.operand_count) {
        return {};
    }
    Emission result{true};
    std::size_t pc = 0, cursor = 0;
    const auto append = [&](Code code, Id id, Ids args) {
        program[pc] = {code, id, cursor, args.size(), pc};
        for (Id arg : args) {
            if (saved_[arg] || graph_.forward[arg].kind == Kind::input) {
                operands[cursor++] = {Source::forward, arg};
            } else {
                const Id producer = location_[arg];
                operands[cursor++] = {Source::replay, producer};
                program[producer].last_use = pc;
            }
        }
        ++pc;
    };

    for (std::size_t first = 0; first < graph_.backward.size();) {
        const auto count = propagate(first);
        for (std::size_t j = 0; j < count; ++j) {
            const auto start = pc;
            for (Id i : candidates_) {
                if (!saved_[i] && (masks_[i] & (Amount{1} << j))) {
                    location_[i] = pc;
                    release_[pc - start] = 0;
                    append(Code::replay, i, graph_.forward[i].inputs);
                }
            }
            const auto consumer = pc;
            append(Code::backward, first + j, graph_.backward[first + j].needs);

            // Allocate each replay output before releasing its dying inputs.
            // Values consumed by the backward step die at the scope boundary.
            Amount live = 0;
            for (auto k = start; k < consumer && !result.peak_overflow; ++k) {
                const auto& inst = program[k];
                const Amount size = graph_.forward[inst.original].bytes;
                if (size > maximum - live) {
                    result.peak_replay_bytes = maximum;
                    result.peak_overflow = true;
                    break;
                }
                live += size;
                result.peak_replay_bytes = std::max(result.peak_replay_bytes, live);
                if (inst.last_use < consumer) {
                    release_[inst.last_use - start] += size;
                }
                live -= release_[k - start];
            }
        }
        first += count;
    }
    return result;
}

}  // namespace remat
