#pragma once

#include <ngram/ring.hpp>

namespace ngram {

// Dispatch must arrange exactly one completion per submitted operation.
// Implementations may enqueue real work or schedule virtual completions.
class Pipeline {
public:
    virtual ~Pipeline() = default;
    virtual void read(ReadWork work) noexcept = 0;
    virtual void stage(StageWork work) noexcept = 0;
    virtual void compute(ComputeWork work) noexcept = 0;
};

// Takes exclusive control of an empty ring for the duration of the round.
// Each engine processes layers in order. Lookahead is 0, 1 or 2.
[[nodiscard]] RingMetrics run_pipeline(TwoLayerPrefetchRing& ring, Pipeline& pipeline,
                                       Layer first, std::uint64_t count, unsigned lookahead = 2);

// Synchronous operations for the built-in three-worker CPU adapter. Different
// methods may run concurrently. Returning publishes the corresponding fence.
class CpuOperations {
public:
    virtual ~CpuOperations() = default;
    virtual void read(Layer layer, std::span<std::byte> host) noexcept = 0;
    virtual void stage(Layer layer, std::span<const std::byte> host,
                       std::span<std::byte> device) noexcept = 0;
    virtual void compute(Layer layer, std::span<const std::byte> device) noexcept = 0;
};

[[nodiscard]] RingMetrics run_threaded(TwoLayerPrefetchRing& ring, CpuOperations& operations,
                                       Layer first, std::uint64_t count, unsigned lookahead = 2);

} // namespace ngram
