#pragma once

#include "graph_fuser/topology.hpp"

#include <array>
#include <cstdint>

namespace graph_fuser {

using Word = std::uint32_t;
inline constexpr std::size_t lane_count = 64;
using Frame = std::array<Word, lane_count>;

struct LayerParams {
    Word post, pre, route;
};

// A plain array permits identical row indexing in host and device code.
struct Parameters {
    LayerParams rows[layer_count];
};

Frame make_input(Word seed);
Parameters make_parameters(Word seed);
Frame reference_round(Frame input, const Parameters& params, std::size_t route_every = 0);

struct ReplayStats {
    std::uint64_t instantiations{}, live_instantiations{};
    std::uint64_t rounds{}, launches{}, eager_copies{}, host_syncs{};
    std::uint64_t parameter_uploads{}, node_rebinds{};
};

namespace detail {

class Accounting {
public:
    void instantiated() noexcept {
        ++stats.instantiations;
        if (ready_) {
            ++stats.live_instantiations;
        }
    }
    void finish_setup() noexcept { ready_ = true; }

    ReplayStats stats{};

private:
    bool ready_ = false;
};

} // namespace detail

class Simulator {
public:
    Simulator(const Dag& dag, const Plan& plan);
    Frame replay(const Frame& input, const Parameters& params) noexcept;
    const ReplayStats& stats() const noexcept { return accounting_.stats; }

private:
    enum class Op { Post, D2H, Route, H2D, Pre };
    struct Instruction {
        Op op;
        std::size_t row;
    };
    struct Command {
        StepKind kind;
        std::vector<Instruction> code;
    };

    std::vector<Command> commands_;
    detail::Accounting accounting_;
    Parameters table_{};
    Frame state_{}, outbound_{}, staging_{}, inbound_{};
};

} // namespace graph_fuser
