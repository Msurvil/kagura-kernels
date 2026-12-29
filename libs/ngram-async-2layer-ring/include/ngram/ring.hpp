#pragma once

#include <ngram/sync.hpp>

#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <span>

namespace ngram {

using Layer = std::uint64_t;

enum class SlotState { Free, Reading, ReadDone, Staging, Ready, Consuming };

struct SlotInfo {
    SlotState state{};
    Layer layer{};
    bool discarding{};
};

struct ReadWork {
    Layer layer;
    std::size_t slot;
    std::span<std::byte> host;
    HostIoEvent done;
};

struct StageWork {
    Layer layer;
    std::size_t slot;
    std::span<const std::byte> host;
    std::span<std::byte> device;
    DeviceStageEvent done;
};

struct ComputeWork {
    Layer layer;
    std::size_t slot;
    std::span<const std::byte> device;
    ComputeDoneEvent done;
};

struct RingMetrics {
    Tick elapsed_cycles{};
    Tick stall_cycles{};
    std::uint64_t consumptions{};
    std::uint64_t prefetch_hits{};
    std::uint64_t discarded{};
    std::size_t occupied{};
    std::size_t peak_occupied{};
    double buffer_utilization{};

    [[nodiscard]] double hit_rate() const noexcept;
    [[nodiscard]] double stall_fraction() const noexcept;
};

class TwoLayerPrefetchRing {
public:
    TwoLayerPrefetchRing(SyncBackend& backend, std::size_t depth, std::size_t bytes_per_slot);
    ~TwoLayerPrefetchRing();
    TwoLayerPrefetchRing(const TwoLayerPrefetchRing&) = delete;
    TwoLayerPrefetchRing& operator=(const TwoLayerPrefetchRing&) = delete;

    [[nodiscard]] std::size_t depth() const noexcept { return depth_; }
    [[nodiscard]] std::size_t bytes_per_slot() const noexcept { return bytes_; }
    [[nodiscard]] SyncBackend& backend() const noexcept { return backend_; }

    // A successful claim transfers exclusive use of the returned spans until
    // done.signal(). All claims are nonblocking with respect to in-flight work.
    [[nodiscard]] std::optional<ReadWork> try_read(Layer layer);
    [[nodiscard]] std::optional<StageWork> try_stage(Layer layer);
    [[nodiscard]] std::optional<ComputeWork> try_consume(Layer layer);

    // Invalidate predictions. Active spans stay pinned through their own fence.
    bool discard(Layer layer);
    std::size_t skip_to(Layer first_kept);
    std::size_t flush();

    void poll();
    [[nodiscard]] SlotInfo slot(std::size_t index);
    [[nodiscard]] RingMetrics metrics();
    void reset_metrics(); // requires an empty ring

private:
    struct Slot;
    template<class Completion>
    Completion arm(Slot& slot, SlotState state);
    [[nodiscard]] Slot* find(Layer layer) noexcept;
    [[nodiscard]] std::span<std::byte> host(std::size_t index) noexcept;
    [[nodiscard]] std::span<std::byte> device(std::size_t index) noexcept;
    Tick refresh() noexcept;
    void release(Slot& slot) noexcept;
    std::size_t invalidate(Layer first, Layer last);

    SyncBackend& backend_;
    const std::size_t depth_;
    const std::size_t bytes_;
    std::unique_ptr<Slot[]> slots_;
    std::unique_ptr<std::byte[]> buffers_;
    std::mutex mutex_;
    std::size_t cursor_{};
    RingMetrics metrics_{};
    Tick start_{};
    Tick sampled_{};
    double occupied_cycles_{};
};

} // namespace ngram
