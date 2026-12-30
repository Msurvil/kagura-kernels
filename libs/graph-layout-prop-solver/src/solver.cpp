#include <glp/solver.hpp>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace glp {
namespace {

constexpr Cost infinity{std::numeric_limits<std::size_t>::max(),
                        std::numeric_limits<std::uint64_t>::max()};

bool better(Cost a, Cost b, Objective objective) noexcept {
    if (objective == Objective::bytes) {
        return std::tie(a.bytes, a.transposes) < std::tie(b.bytes, b.transposes);
    }
    return std::tie(a.transposes, a.bytes) < std::tie(b.transposes, b.bytes);
}

} // namespace

Plan::Plan(std::span<const Allowed> nodes, std::span<const Edge> edges, Limits limits) {
    if (limits.max_states == 0) {
        throw std::invalid_argument("the empty frontier needs one state");
    }

    std::vector<std::size_t> last(nodes.size());
    std::uint64_t total = 0;
    for (const Edge& edge : edges) {
        if (edge.from >= edge.to || edge.to >= nodes.size()) {
            throw std::invalid_argument("expected 0 <= from < to < node count");
        }
        if (edge.bytes > infinity.bytes - total) {
            throw std::overflow_error("total edge bytes exceed uint64_t");
        }
        total += edge.bytes;
        last[edge.from] = std::max(last[edge.from], edge.to);
    }

    std::vector<Edge> sorted(edges.begin(), edges.end());
    std::sort(sorted.begin(), sorted.end(), [](const Edge& a, const Edge& b) {
        return a.to < b.to;
    });
    inputs_.reserve(edges.size());
    steps_.reserve(nodes.size());
    std::vector<std::size_t> live;
    std::vector<std::size_t> strides(nodes.size(), 1);

    for (std::size_t i = 0; i < nodes.size(); ++i) {
        Step step;
        const unsigned mask = static_cast<unsigned>(nodes[i]);
        if (mask == 0 || mask > static_cast<unsigned>(Allowed::all)) {
            throw std::invalid_argument("invalid layout mask");
        }
        for (unsigned j = 0; j < 3; ++j) {
            if (mask & (1u << j)) {
                step.choices.values[step.choices.count++] = static_cast<Layout>(j);
            }
        }

        // Inputs read the previous frontier, including producers expiring here.
        while (inputs_.size() < sorted.size() && sorted[inputs_.size()].to == i) {
            const Edge& edge = sorted[inputs_.size()];
            inputs_.push_back({edge.bytes, strides[edge.from], steps_[edge.from].choices});
        }
        step.inputs_end = inputs_.size();

        // Least significant digit first, in descending order of last use.
        // Expiring producers therefore occupy a contiguous high-order suffix.
        while (!live.empty() && last[live.back()] == i) {
            live.pop_back();
        }
        if (last[i] > i && step.choices.count > 1) {
            auto pos = std::find_if(live.begin(), live.end(), [&](std::size_t id) {
                return last[id] < last[i];
            });
            live.insert(pos, i);
        }

        for (std::size_t id : live) {
            strides[id] = step.states;
            const auto radix = id == i ? step.choices.count : steps_[id].choices.count;
            if (id == i) {
                step.stride = step.states;
            } else {
                step.survivors *= radix;
            }
            if (step.states > limits.max_states / radix) {
                throw std::length_error("frontier state limit exceeded");
            }
            step.states *= radix;
        }
        if (step.states > limits.max_trace_entries - trace_size_) {
            throw std::length_error("trace entry limit exceeded");
        }
        peak_ = std::max(peak_, step.states);
        trace_size_ += step.states;
        steps_.push_back(step);
    }
}

Workspace::Workspace(const Plan& plan)
    : first_(plan.peak_states()), second_(plan.peak_states()), trace_(plan.trace_entries()) {}

Cost Plan::solve(std::span<Layout> output, Workspace& workspace, Objective objective) const {
    if (output.size() != node_count()) {
        throw std::invalid_argument("output must contain one layout per node");
    }
    if (workspace.first_.size() < peak_ || workspace.second_.size() < peak_ ||
        workspace.trace_.size() < trace_size_) {
        throw std::length_error("insufficient workspace");
    }
    if (objective != Objective::transposes && objective != Objective::bytes) {
        throw std::invalid_argument("unknown objective");
    }

    auto* previous = workspace.first_.data();
    auto* next = workspace.second_.data();
    previous[0] = {};
    std::size_t states = 1;
    std::size_t trace = 0;
    std::size_t begin = 0;
    for (const Step& step : steps_) {
        std::fill_n(next, step.states, infinity);
        const auto count = step.choices.count;
        for (std::size_t state = 0; state < states; ++state) {
            std::array<Cost, 3> costs{previous[state], previous[state], previous[state]};
            for (std::size_t k = begin; k < step.inputs_end; ++k) {
                const Input& input = inputs_[k];
                const auto digit = (state / input.stride) % input.choices.count;
                const Layout source = input.choices.values[digit];
                for (std::size_t j = 0; j < count; ++j) {
                    if (source != step.choices.values[j]) {
                        ++costs[j].transposes;
                        costs[j].bytes += input.bytes;
                    }
                }
            }

            // Drop expired digits, then make room for the new digit. A zero
            // stride merges all choices for a sink or a fixed-layout node.
            std::size_t base = state % step.survivors;
            if (step.stride != 0) {
                const auto high = base / step.stride;
                base += high * (count - 1) * step.stride;
            }
            for (std::size_t j = 0; j < count; ++j) {
                const auto target = base + j * step.stride;
                if (better(costs[j], next[target], objective)) {
                    next[target] = costs[j];
                    workspace.trace_[trace + target] = {state, step.choices.values[j]};
                }
            }
        }
        std::swap(previous, next);
        begin = step.inputs_end;
        states = step.states;
        trace += states;
    }

    // The final frontier is empty, so its only state is zero.
    std::size_t state = 0;
    for (std::size_t i = steps_.size(); i > 0; --i) {
        trace -= steps_[i - 1].states;
        const auto& choice = workspace.trace_[trace + state];
        output[i - 1] = choice.layout;
        state = choice.previous;
    }
    return previous[0];
}

} // namespace glp
