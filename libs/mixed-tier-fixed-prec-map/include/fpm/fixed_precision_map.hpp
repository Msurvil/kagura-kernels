#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace fpm {

using Tier = std::uint8_t;
using Fingerprint = std::array<std::uint8_t, 32>;

struct Expert {
    std::uint32_t layer;
    std::uint32_t expert_id;
    bool operator==(const Expert&) const = default;
};

enum class BatchBackend : std::uint8_t { automatic, scalar, avx2 };

[[nodiscard]] bool avx2_available() noexcept;

class Builder;

class alignas(64) FixedPrecisionMap final {
public:
    FixedPrecisionMap(const FixedPrecisionMap&) noexcept = default;
    FixedPrecisionMap& operator=(const FixedPrecisionMap&) = delete;

    [[nodiscard]] std::uint32_t num_layers() const noexcept { return layers_; }
    [[nodiscard]] std::uint32_t num_experts() const noexcept { return experts_; }
    [[nodiscard]] std::uint8_t num_tiers() const noexcept { return tiers_; }
    [[nodiscard]] std::uint8_t bits_per_entry() const noexcept { return bits_; }
    [[nodiscard]] std::span<const std::uint64_t> tier_bytes() const noexcept {
        return {costs_.data(), tiers_};
    }
    [[nodiscard]] std::uint64_t layer_bytes(std::uint32_t layer) const;
    [[nodiscard]] const Fingerprint& fingerprint() const noexcept { return digest_; }
    [[nodiscard]] std::string fingerprint_hex() const;

    // Both coordinates must be in range. Use at() for untrusted coordinates.
    [[nodiscard]] Tier lookup(std::uint32_t layer, std::uint32_t expert_id) const noexcept {
        const auto index = layer * experts_ + expert_id;
        const auto word = static_cast<std::uint32_t>(words_.get()[index >> word_shift_]);
        return static_cast<Tier>((word >> ((index * bits_) & 31u)) & mask_);
    }
    [[nodiscard]] Tier at(std::uint32_t layer, std::uint32_t expert_id) const;

    // Requires disjoint input and output. Failure leaves output unchanged.
    [[nodiscard]] bool lookup_batch(std::span<const Expert> input, std::span<Tier> output,
                                   BatchBackend backend = BatchBackend::automatic) const noexcept;

    [[nodiscard]] std::vector<std::uint8_t> serialize() const;
    [[nodiscard]] static FixedPrecisionMap deserialize(std::span<const std::uint8_t> bytes);
    [[nodiscard]] std::string to_json() const;
    [[nodiscard]] std::string to_text() const;

private:
    friend class Builder;
    FixedPrecisionMap(std::uint32_t layers, std::uint32_t experts,
                      std::span<const std::uint64_t> costs, std::span<const std::uint8_t> payload,
                      std::span<const std::uint64_t> budgets, Fingerprint digest);

    std::shared_ptr<const int[]> words_;
    std::uint32_t layers_;
    std::uint32_t experts_;
    std::uint8_t tiers_;
    std::uint8_t bits_;
    std::uint8_t word_shift_;
    std::uint8_t mask_;
    bool use_avx2_ = avx2_available();
    Fingerprint digest_;
    std::array<std::uint64_t, 16> costs_{};
};

class Builder final {
public:
    // All entries start at tier zero. Budgets apply to the final assignments.
    Builder(std::uint32_t layers, std::uint32_t experts, std::span<const std::uint64_t> tier_bytes,
            std::uint64_t layer_budget = (std::numeric_limits<std::uint64_t>::max)());

    Builder& set(std::uint32_t layer, std::uint32_t expert_id, std::uint32_t tier);
    Builder& set_layer_budget(std::uint32_t layer, std::uint64_t bytes);
    [[nodiscard]] FixedPrecisionMap build() const;

private:
    std::uint32_t layers_;
    std::uint32_t experts_;
    std::uint8_t bits_;
    std::vector<std::uint64_t> costs_;
    std::vector<std::uint8_t> payload_;
    std::vector<std::uint64_t> budgets_;
};

struct Change {
    Expert key;
    Tier before;
    Tier after;
    bool operator==(const Change&) const = default;
};

// Compatible maps must have identical dimensions and tier definitions.
[[nodiscard]] std::vector<Change> diff(const FixedPrecisionMap& before, const FixedPrecisionMap& after);

} // namespace fpm
