#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace hsp {

struct ReplayEvent {
  std::uint32_t layer{};
  std::uint32_t expert{};
};

struct ProfileComparison {
  std::vector<double> jaccard_overlap;
  std::vector<double> cosine_similarity;
  std::vector<double> cold_start_hit_rate_lift;
};

class HotsetProfile {
 public:
  HotsetProfile(std::size_t num_layers, std::size_t num_experts,
                double half_life_tokens, std::uint64_t decay_every_n_tokens);

  std::size_t num_layers() const noexcept { return num_layers_; }
  std::size_t num_experts() const noexcept { return num_experts_; }
  double half_life_tokens() const noexcept { return half_life_tokens_; }
  std::uint64_t decay_every_n_tokens() const noexcept { return decay_every_n_tokens_; }
  std::uint64_t total_tokens() const noexcept { return total_tokens_; }

  // One routing observation. No memory is allocated by this method.
  void update(std::size_t layer, std::size_t expert, double gate_weight = 1.0);
  // Advances time without adding a routing observation.
  void advance_tokens(std::uint64_t tokens);

  // Adds another profile exactly in floating point, applying domain_weight to
  // its frequency and gate-mass arrays. Dimensions and decay settings must match.
  void merge(const HotsetProfile& other, double domain_weight = 1.0);

  double frequency(std::size_t layer, std::size_t expert) const;
  double gate_mass(std::size_t layer, std::size_t expert) const;
  std::span<const double> frequencies() const noexcept { return frequencies_; }
  std::span<const double> gate_masses() const noexcept { return gate_masses_; }

  // Returns up to slots_per_layer expert ids for each layer, sorted by score,
  // then gate mass, then expert id. Scores are decayed routing frequencies.
  std::vector<std::vector<std::uint32_t>> compute_warm_plan(
      std::size_t slots_per_layer) const;

 private:
  friend std::vector<std::uint8_t> encode(const HotsetProfile& profile);
  friend HotsetProfile decode(std::span<const std::uint8_t> bytes);
  friend ProfileComparison compare_profiles(const HotsetProfile&, const HotsetProfile&,
                                            std::span<const ReplayEvent>, std::size_t);

  void decay_periods(std::uint64_t periods);
  std::size_t offset(std::size_t layer, std::size_t expert) const noexcept {
    return layer * num_experts_ + expert;
  }

  std::size_t num_layers_;
  std::size_t num_experts_;
  double half_life_tokens_;
  std::uint64_t decay_every_n_tokens_;
  std::uint64_t total_tokens_{};
  std::uint64_t tokens_since_decay_{};
  double decay_factor_;
  std::vector<double> frequencies_;
  std::vector<double> gate_masses_;
  std::vector<std::vector<std::uint32_t>> warm_plan_hint_;
};

std::vector<std::uint8_t> encode(const HotsetProfile& profile);
HotsetProfile decode(std::span<const std::uint8_t> bytes);
inline std::vector<std::uint8_t> encode_hsp1(const HotsetProfile& profile) { return encode(profile); }
inline HotsetProfile decode_hsp1(std::span<const std::uint8_t> bytes) { return decode(bytes); }

ProfileComparison compare_profiles(const HotsetProfile& a, const HotsetProfile& b,
                                   std::span<const ReplayEvent> replay,
                                   std::size_t slots_per_layer);
ProfileComparison compare_profiles(const HotsetProfile& a, const HotsetProfile& b,
                                   std::size_t slots_per_layer);

std::uint32_t crc32c(std::span<const std::uint8_t> bytes) noexcept;

}  // namespace hsp
