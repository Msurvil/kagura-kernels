#pragma once

#include "draft_promo/stream_event_backend.hpp"

#include <cstddef>
#include <memory>

namespace draft_promo {

// A single producer and one worker per stream. Only wait and teardown block.
class CpuBackend final : public StreamEventBackend {
public:
    explicit CpuBackend(std::size_t capacity_per_stream = 256);
    ~CpuBackend() override;
    CpuBackend(const CpuBackend&) = delete;
    CpuBackend& operator=(const CpuBackend&) = delete;

    [[nodiscard]] Fence try_submit(Stream stream, Job job) noexcept override;
    [[nodiscard]] std::uint64_t completed(Stream stream) const noexcept override;
    bool wait(Fence fence) noexcept override;

private:
    struct Lane;
    std::unique_ptr<Lane> transfer_;
    std::unique_ptr<Lane> compute_;
};

} // namespace draft_promo
