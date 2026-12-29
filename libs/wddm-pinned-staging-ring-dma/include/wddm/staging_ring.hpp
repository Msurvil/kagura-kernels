// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace wddm {

inline constexpr std::size_t slot_alignment = 4096;

struct Config {
    std::size_t slots = 2;
    std::size_t slot_bytes = 4 * 1024 * 1024;
    std::size_t max_segments = 64;
    bool coalesce = true;
};

struct Chunk {
    std::span<const std::byte> source;
    std::size_t destination_offset;
};

struct Statistics {
    std::uint64_t bytes = 0;
    std::uint64_t copies = 0;      // DMA descriptors after merging and splitting
    std::uint64_t submissions = 0; // published slots
    std::uint64_t stalls = 0;      // blocking waits to reclaim a full ring
};

// A fence covers all submissions up to and including this sequence on its ring.
class Fence {
public:
    [[nodiscard]] std::uint64_t sequence() const noexcept { return sequence_; }

private:
    friend class Ring;
    Fence(std::uint64_t owner, std::uint64_t sequence) : owner_(owner), sequence_(sequence) {}
    std::uint64_t owner_;
    std::uint64_t sequence_;
};

// Single producer. Serialize calls, including polling, externally.
class Ring {
public:
    virtual ~Ring() = default;
    Ring(const Ring&) = delete;
    Ring& operator=(const Ring&) = delete;
    Ring(Ring&&) = delete;
    Ring& operator=(Ring&&) = delete;

    // Copies inputs before returning. Splits across slots, waiting for space if needed.
    [[nodiscard]] Fence submit(std::span<const Chunk> chunks);

    // Atomic single-slot submission. Returns nullopt on pressure, throws length_error
    // if the request can never fit. Neither case stages any input bytes.
    [[nodiscard]] std::optional<Fence> try_submit(std::span<const Chunk> chunks);
    [[nodiscard]] bool ready(Fence fence);
    void wait(Fence fence);
    void drain();

    [[nodiscard]] Config config() const noexcept { return config_; }
    [[nodiscard]] Statistics statistics() const noexcept { return stats_; }
    [[nodiscard]] std::size_t pending() const noexcept;
    [[nodiscard]] std::size_t slot_stride() const noexcept { return stride_; }
    // For alignment and residency diagnostics. Never use staging memory as input.
    [[nodiscard]] const std::byte* slot_data(std::size_t index) const;

protected:
    Ring(std::size_t destination_bytes, Config config);

    struct Segment {
        std::size_t source_offset;
        std::size_t destination_offset;
        std::size_t bytes;
        bool operator==(const Segment&) const = default;
    };

    [[nodiscard]] std::size_t storage_bytes() const noexcept { return stride_ * config_.slots; }
    [[nodiscard]] std::vector<Segment> single_layout(std::span<const Chunk> chunks) const;

private:
    struct Cursor {
        std::span<const Chunk> chunks;
        std::size_t offset = 0;
        void skip_empty() noexcept;
    };

    struct Plan {
        std::size_t bytes = 0;
        std::size_t count = 0;
    };

    // Metadata and source bytes remain stable until complete() reports success.
    virtual std::byte* storage() const noexcept = 0;
    virtual void enqueue(std::size_t slot, std::span<const Segment> segments) = 0;
    virtual bool complete(std::size_t slot, bool block) = 0;

    void check_state() const;
    void check_fence(Fence fence) const;
    [[nodiscard]] Cursor validate(std::span<const Chunk> chunks) const;
    [[nodiscard]] Plan pack(Cursor& cursor, Segment* output, std::byte* data) const;
    [[nodiscard]] Plan one_slot(Cursor cursor, Segment* output) const;
    bool retire(bool block);
    bool publish(Cursor& cursor, bool block);

    Config config_;
    std::size_t destination_bytes_;
    std::size_t stride_;
    std::vector<Segment> segments_;
    std::uint64_t owner_;
    Statistics stats_;
    std::uint64_t completed_ = 0;
    bool failed_ = false;
};

// Deterministic delayed DMA. Waiting commits copies in FIFO order.
class HostRing final : public Ring {
public:
    explicit HostRing(std::span<std::byte> destination, Config config = {});
    ~HostRing() override;

private:
    std::byte* storage() const noexcept override { return data_; }
    void enqueue(std::size_t slot, std::span<const Segment> segments) override;
    bool complete(std::size_t slot, bool block) override;

    std::span<std::byte> destination_;
    std::vector<std::span<const Segment>> queued_;
    std::byte* data_;
};

// Independent synchronous scatter-copy reference. Sources must not alias destination.
void reference_copy(std::span<std::byte> destination, std::span<const Chunk> chunks);

} // namespace wddm
