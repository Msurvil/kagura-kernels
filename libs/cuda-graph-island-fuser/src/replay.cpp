#include "graph_fuser/operations.hpp"

#include <bit>
#include <utility>

namespace graph_fuser {

Frame make_input(Word seed) {
    Frame input{};
    for (auto& value : input) {
        value = seed;
        seed += 0x01030507u;
    }
    return input;
}

Parameters make_parameters(Word seed) {
    Parameters params{};
    for (auto& row : params.rows) {
        row = {seed + 11u, 3u * seed + 7u, seed | 1u};
        seed += 101u;
    }
    return params;
}

Frame reference_round(Frame input, const Parameters& params, std::size_t route_every) {
    // Scalar, lane-major oracle independent of graph traversal and copy buffers.
    for (auto& x : input) {
        for (std::size_t i = 0; i < layer_count; ++i) {
            const auto row = params.rows[i];
            x = std::rotl(x + row.post, 7) * 33u;
            if (route_every && (i + 1) % route_every == 0) {
                x = x % 2 ? x ^ row.route : x + row.route;
            }
            x = (x ^ row.pre) * 17u + 13u;
        }
    }
    return input;
}

Simulator::Simulator(const Dag& dag, const Plan& plan) {
    validate_plan(dag, plan);
    commands_.reserve(plan.steps.size());
    for (const auto& step : plan.steps) {
        Command command{step.kind, {}};
        command.code.reserve(step.nodes.size());
        for (const auto id : step.nodes) {
            const auto& node = dag.nodes[id];
            if (const auto* kernel = std::get_if<KernelNode>(&node)) {
                if (kernel->kernel == Kernel::Post) {
                    command.code.push_back({Op::Post, kernel->layer});
                } else {
                    command.code.push_back({Op::Pre, kernel->layer - 1});
                }
            } else if (const auto* barrier = std::get_if<HostBarrier>(&node)) {
                command.code.push_back({Op::Route, barrier->layer});
            } else {
                const bool d2h = std::holds_alternative<MemcpyD2H>(node);
                command.code.push_back({d2h ? Op::D2H : Op::H2D, 0});
            }
        }
        commands_.push_back(std::move(command));
        if (step.kind == StepKind::Graph) {
            accounting_.instantiated();
        }
    }
    accounting_.finish_setup();
}

Frame Simulator::replay(const Frame& input, const Parameters& params) noexcept {
    auto& stats = accounting_.stats;
    state_ = input;
    table_ = params;
    ++stats.parameter_uploads;
    for (const auto& command : commands_) {
        switch (command.kind) {
        case StepKind::Graph: ++stats.launches; break;
        case StepKind::EagerCopy: ++stats.eager_copies; break;
        case StepKind::Host: ++stats.host_syncs; break;
        }
        for (const auto& instruction : command.code) {
            const auto& row = table_.rows[instruction.row];
            switch (instruction.op) {
            case Op::Post:
                for (std::size_t i = 0; i < lane_count; ++i) {
                    outbound_[i] = detail::post_word(state_[i], row.post);
                }
                break;
            case Op::D2H: staging_ = outbound_; break;
            case Op::Route:
                for (auto& value : staging_) {
                    value = detail::route_word(value, row.route);
                }
                break;
            case Op::H2D: inbound_ = staging_; break;
            case Op::Pre:
                for (std::size_t i = 0; i < lane_count; ++i) {
                    state_[i] = detail::pre_word(inbound_[i], row.pre);
                }
                break;
            }
        }
    }
    ++stats.host_syncs;
    ++stats.rounds;
    return state_;
}

} // namespace graph_fuser
