#pragma once

#include <cstddef>
#include <span>

namespace gla {

// Producers are numbered from 1 through the number of scheduled operators.
// Producer 0 denotes an input already resident in the workspace.
struct Tensor {
    std::size_t bytes;
    std::size_t producer;
    std::size_t alignment = 1;
    bool retained = false;
};

struct Use {
    std::size_t tensor;
    std::size_t consumer;
};

// Closed lifetime [first, last]. Sizes and alignments are in bytes.
struct Interval {
    std::size_t first;
    std::size_t last;
    std::size_t bytes;
    std::size_t alignment = 1;
};

enum class Status {
    ok,
    insufficient_storage,
    invalid_producer,
    invalid_use,
    invalid_interval,
    invalid_alignment,
    overflow
};

// One entry per tensor. Contents need not be reset between calls.
struct Scratch {
    std::size_t id{};
    std::size_t offset{};
    std::size_t next{};
};

struct Result {
    Status status = Status::ok;
    std::size_t peak_bytes = 0;
    std::size_t lower_bound = 0;
    std::size_t alignment = 1;
    bool optimal = false;
};

// Uses may arrive in any order. Each consumer must follow its producer.
[[nodiscard]] Status analyze(std::size_t steps, std::span<const Tensor> tensors,
                             std::span<const Use> uses, std::span<Interval> intervals) noexcept;

// All spans must be disjoint. Offsets and scratch each need intervals.size()
// entries. The optional search budget counts additional partial placements.
[[nodiscard]] Result plan(std::span<const Interval> intervals, std::span<std::size_t> offsets,
                          std::span<Scratch> scratch, std::size_t search_budget = 0) noexcept;

} // namespace gla
