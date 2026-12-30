#pragma once

#include <graph_alias/verifier.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace workload {

namespace ga = graph_alias;

struct Candidate {
    ga::Op op;
    bool expected;
};

struct Batch {
    ga::Graph graph;
    std::vector<Candidate> cases;
};

// The original machine has 64 input bytes and 32 separate output bytes.
// The proposed machine puts the output inside the input arena at 'base'.
// Assign a distinct token to each definition and compare every observed read.
class Replay {
public:
    explicit Replay(std::size_t base) : base_(base) {
        for (std::size_t i = 0; i < original_.size(); ++i) {
            original_[i] = ++token_;
            shared_[physical(i)] = token_;
        }
    }

    void begin_step() { touched_.fill(0); }

    void access(std::size_t begin, std::size_t length, ga::Mode mode) {
        for (std::size_t i = begin; i < begin + length; ++i) {
            const auto at = physical(i);
            // Different logical operands must not gain a same-step write alias.
            const unsigned side = i < 64 ? 1U : 2U;
            touched_[at] |= side;
            if (mode != ga::Mode::read) touched_[at] |= 4U;
            if (touched_[at] == 7U) valid_ = false;
            if (mode != ga::Mode::write && original_[i] != shared_[at]) valid_ = false;
            if (mode != ga::Mode::read) pending_[i] = true;
        }
    }

    void finish_step() {
        for (std::size_t i = 0; i < pending_.size(); ++i) {
            if (pending_[i]) {
                original_[i] = ++token_;
                shared_[physical(i)] = token_;
                pending_[i] = false;
            }
        }
    }

    [[nodiscard]] bool valid() const { return valid_; }

private:
    std::size_t physical(std::size_t i) const { return i < 64 ? i : base_ + (i - 64); }

    std::size_t base_;
    unsigned token_ = 0;
    bool valid_ = true;
    std::array<unsigned, 96> original_{};
    std::array<unsigned, 64> shared_{};
    std::array<unsigned, 64> touched_{};
    std::array<bool, 96> pending_{};
};

inline Batch generate(std::uint32_t seed, std::size_t count) {
    std::mt19937 random(seed);
    auto draw = [&random](std::size_t bound) -> std::size_t { return random() % bound; };
    Batch batch;
    auto& graph = batch.graph;
    batch.cases.reserve(count);
    using enum ga::Mode;
    constexpr std::array modes{read, write, read_write};

    for (std::size_t n = 0; n < count; ++n) {
        const auto arena = graph.add_buffer(64);
        const auto base = 8 + draw(17);
        const auto x = graph.slice(graph.slice(arena, 8, 48), base - 8, 32);
        const auto y = graph.add_buffer(32);
        graph.add_op({{arena, write}});
        const auto op = graph.add_op({{x, read}, {y, write}}, {{0, 1}});
        Replay replay(base);

        const auto steps = 1 + draw(8);
        for (std::size_t step = 0; step <= steps; ++step) {
            const bool final = step == steps;
            replay.begin_step();
            std::array<ga::Access, 3> args{};
            const auto arity = final ? draw(3) : 1 + draw(3);
            for (std::size_t j = 0; j < arity; ++j) {
                const bool output = draw(2) != 0;
                const std::size_t extent = output ? 32 : 64;
                const auto start = draw(extent);
                const auto bytes = draw(extent - start + 1);
                const auto mode = final ? read : modes[draw(modes.size())];
                const auto view = graph.slice(output ? y : arena, start, bytes);
                args[j] = {view, mode};
                if (final) graph.observe(view);
                replay.access((output ? 64 : 0) + start, bytes, mode);
            }
            if (!final) graph.add_op(std::span<const ga::Access>(args).first(arity));
            replay.finish_step();
        }
        batch.cases.push_back({op, replay.valid()});
    }
    return batch;
}

} // namespace workload
