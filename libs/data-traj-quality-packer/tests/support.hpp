#pragma once

#include "traj_packer/pipeline.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace checks {

[[noreturn]] inline void fail(const char* expression, const char* file, int line) {
    std::fprintf(stderr, "%s:%d check failed: %s\n", file, line, expression);
    std::abort();
}

#define CHECK(...) do { if (!(__VA_ARGS__)) ::checks::fail(#__VA_ARGS__, __FILE__, __LINE__); } while (false)

template<class Error, class Fn>
void throws(Fn fn) {
    try {
        fn();
    } catch (const Error&) {
        return;
    }
    ::checks::fail("expected exception", __FILE__, __LINE__);
}

namespace tp = traj_packer;

struct Record {
    std::uint64_t id;
    std::vector<tp::Token> tokens;
    std::vector<tp::Turn> turns;
    std::vector<tp::CodeBlock> blocks;
    std::vector<tp::Outcome> outcomes{tp::Outcome::passed};

    explicit Record(std::uint32_t length, std::uint64_t source = 1)
        : id(source), tokens(length),
          turns{{tp::Role::user, 0, 1}, {tp::Role::assistant, 1, length}},
          blocks{{1, length}} {
        std::iota(tokens.begin(), tokens.end(), static_cast<tp::Token>(source * 100000));
    }

    tp::Trajectory view() const { return {id, turns, blocks, outcomes, tokens}; }
};

struct Snapshot {
    std::vector<tp::Token> input;
    std::vector<std::uint32_t> positions;
    std::vector<std::int32_t> docs;
    std::vector<std::uint8_t> loss;
    std::vector<std::uint32_t> prefix;
    std::vector<tp::Document> sources;

    explicit Snapshot(const tp::PackedBin& bin)
        : input(bin.input_ids.begin(), bin.input_ids.end()),
          positions(bin.position_ids.begin(), bin.position_ids.end()),
          docs(bin.doc_ids.begin(), bin.doc_ids.end()),
          loss(bin.loss_mask.begin(), bin.loss_mask.end()),
          prefix(bin.cu_seqlens.begin(), bin.cu_seqlens.end()),
          sources(bin.documents.begin(), bin.documents.end()) {}

    tp::PackedBin view() const { return {input, positions, docs, loss, prefix, sources}; }
    bool operator==(const Snapshot&) const = default;
};

struct Decision {
    std::uint64_t id;
    tp::Score score;
    bool operator==(const Decision&) const = default;
};

struct Recorder : tp::Sink {
    std::vector<Decision> good;
    std::vector<Decision> bad;
    std::vector<Snapshot> bins;

    void accepted(const tp::Trajectory& trajectory, tp::Score score) override {
        CHECK(score.accepted());
        good.push_back({trajectory.id, score});
    }
    void rejected(const tp::Trajectory& trajectory, tp::Score score) override {
        CHECK(!score.accepted());
        bad.push_back({trajectory.id, score});
    }
    void packed(const tp::PackedBin& bin) override { bins.emplace_back(bin); }
};

} // namespace checks
