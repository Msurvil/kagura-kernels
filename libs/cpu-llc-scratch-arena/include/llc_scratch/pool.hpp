#pragma once

#include "llc_scratch/arena.hpp"

#include <memory>
#include <span>

namespace llc_scratch {

class PerCoreScratchPool final {
public:
    PerCoreScratchPool(std::size_t worker_count, std::size_t bytes_per_worker);
    // Entry w describes the intended physical location of worker w.
    PerCoreScratchPool(std::span<const CoreLocation> placements, std::size_t bytes_per_worker);
    PerCoreScratchPool(const PerCoreScratchPool&) = delete;
    PerCoreScratchPool& operator=(const PerCoreScratchPool&) = delete;

    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] std::size_t stride_bytes() const noexcept { return stride_; }
    [[nodiscard]] ScratchArena& worker(std::size_t id);

private:
    struct SlabDeleter {
        void operator()(std::byte* p) const noexcept;
    };
    void initialize(std::span<const CoreLocation> placements, std::size_t bytes_per_worker);

    std::size_t size_;
    std::size_t stride_;
    std::unique_ptr<std::byte[], SlabDeleter> slab_;
    std::unique_ptr<ScratchArena[]> arenas_;
};

} // namespace llc_scratch
