// SPDX-License-Identifier: MIT
#pragma once

#include <wddm/staging_ring.hpp>

#include <memory>

namespace wddm {

// Use on one current CUDA device for the entire lifetime of the ring.
// The caller owns the device destination and keeps it alive until destruction.
class CudaRing final : public Ring {
public:
    CudaRing(void* device_destination, std::size_t destination_bytes, Config config = {});
    ~CudaRing() override;

    // Drain and capture one H2D graph per slot on the private stream. Only
    // lengths and destination offsets are used. Other layouts use direct DMA.
    void capture(std::span<const Chunk> pattern);
    [[nodiscard]] std::uint64_t graph_launches() const noexcept;

private:
    std::byte* storage() const noexcept override;
    void enqueue(std::size_t slot, std::span<const Segment> segments) override;
    bool complete(std::size_t slot, bool block) override;

    struct Resources;
    std::unique_ptr<Resources> resources_;
};

} // namespace wddm
