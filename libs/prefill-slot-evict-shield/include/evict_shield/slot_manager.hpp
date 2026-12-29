#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace evict_shield {

using ExpertId = std::uint64_t;
using RequestId = std::uint64_t;
using SlotId = std::uint32_t;
inline constexpr SlotId no_slot = (std::numeric_limits<SlotId>::max)();

struct Config {
    std::size_t capacity = 0;
    std::size_t min_decode_floor = 0;  // Number of slots reserved for Decode.
    std::size_t tail_tokens = 0;
};

enum class Phase { Decode, Prefill };
enum class Queue { DecodeProtected, PrefillScratch };
enum class Status { Hit, Inserted, Blocked, WrongPhase, InvalidToken };

struct Access {
    Status status;
    SlotId slot = no_slot;
    std::optional<ExpertId> evicted = std::nullopt;
    bool promoted = false;  // Scratch to protected, including immediate tail admission.
};

struct Resident {
    ExpertId expert;
    Queue queue;
    std::uint32_t pins;
};

// One layer, one externally serialized stream. Slot payloads belong to the caller.
class SlotManager {
public:
    explicit SlotManager(Config config);
    SlotManager(const SlotManager&) = delete;
    SlotManager& operator=(const SlotManager&) = delete;

    [[nodiscard]] bool EnterPrefill(RequestId request, std::size_t token_count) noexcept;
    [[nodiscard]] bool ExitPrefill() noexcept;
    // Use the same zero-based token index for all experts routed by one token.
    [[nodiscard]] Access PrefillStep(ExpertId expert, std::size_t token_index) noexcept;
    // Decode belongs to the latest request, even after ExitPrefill().
    [[nodiscard]] Access DecodeStep(ExpertId expert) noexcept;

    // Neither observation changes recency or promotion eligibility.
    [[nodiscard]] SlotId Lookup(ExpertId expert) const noexcept;
    [[nodiscard]] std::optional<Resident> Inspect(SlotId slot) const noexcept;
    // Nestable. The last Unpin returns the slot at the newest end of its ring.
    [[nodiscard]] bool Pin(SlotId slot) noexcept;
    [[nodiscard]] bool Unpin(SlotId slot) noexcept;
    [[nodiscard]] bool Erase(ExpertId expert) noexcept;

    [[nodiscard]] Phase phase() const noexcept { return phase_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return slots_.size(); }
    [[nodiscard]] std::size_t protected_count() const noexcept;
    [[nodiscard]] std::size_t scratch_count() const noexcept;
    [[nodiscard]] std::size_t pinned_count() const noexcept { return pinned_; }
    // Diagnostic scan of all slots, rings and index entries.
    [[nodiscard]] bool CheckInvariants() const noexcept;

private:
    // Admitted experts have passed the Prefill filter but have no Decode hit yet.
    enum class Segment : std::uint8_t { Free, Scratch, Admitted, Recent, Frequent, Count };
    struct Slot {
        ExpertId expert = 0;
        RequestId request = 0;
        SlotId prev = no_slot;
        SlotId next = no_slot;
        std::uint32_t pins = 0;
        Segment segment = Segment::Free;
    };
    // Circular intrusive lists contain only evictable slots. Size includes pins.
    struct Ring {
        SlotId oldest = no_slot;
        std::size_t size = 0;
    };
    using Rings = std::array<Ring, static_cast<std::size_t>(Segment::Count)>;
    [[nodiscard]] Ring& ring(Segment segment) noexcept;
    [[nodiscard]] const Ring& ring(Segment segment) const noexcept;
    void unlink(SlotId id) noexcept;
    void append(SlotId id) noexcept;
    void move_to(SlotId id, Segment segment) noexcept;
    void touch_decode(SlotId id) noexcept;
    [[nodiscard]] SlotId victim(bool prefill, bool tail) const noexcept;
    [[nodiscard]] Access access(ExpertId expert, bool prefill, bool tail) noexcept;

    [[nodiscard]] std::size_t home(ExpertId expert) const noexcept;
    [[nodiscard]] std::size_t probe(ExpertId expert) const noexcept;
    void remove_index(ExpertId expert) noexcept;

    Config config_;
    std::vector<Slot> slots_;
    std::vector<SlotId> index_;
    Rings rings_{};
    std::size_t pinned_ = 0;
    Phase phase_ = Phase::Decode;
    RequestId request_ = 0;
    std::size_t tokens_ = 0;
};

}  // namespace evict_shield
