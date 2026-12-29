#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace report_engine {

using NodeId = std::size_t;
inline constexpr NodeId kNoParent = std::numeric_limits<NodeId>::max();

struct Node {
  NodeId parent{kNoParent};
  double branch_probability{1.0};
  double acceptance_probability{1.0};
};

// A rooted token tree. The branch probability on a child is conditional on
// reaching its parent. Acceptance probabilities are conditional on reaching a
// token, and a rejected token terminates the sampled path.
class Topology {
 public:
  static constexpr std::size_t kMaxNodes = 16;

  Topology() = default;

  static Topology from_nodes(std::vector<Node> nodes);
  static Topology chain(std::size_t token_count,
                        double acceptance_probability = 0.8);
  static Topology tree(const std::vector<std::size_t>& branching_factors,
                      const std::vector<double>& acceptance_by_level);

  [[nodiscard]] std::size_t node_count() const noexcept { return nodes_.size(); }
  [[nodiscard]] std::size_t depth() const noexcept { return depth_; }
  [[nodiscard]] const Node& node(NodeId id) const;
  [[nodiscard]] std::span<const NodeId> children(NodeId id) const;
  [[nodiscard]] const std::vector<Node>& nodes() const noexcept { return nodes_; }

  // Exact dynamic-programming expectation for the number of accepted tokens.
  [[nodiscard]] double expected_accepted_tokens() const noexcept;

  // Sum of all root-to-leaf branch-selection probabilities. This is one for a
  // valid tree and is useful as a probability-conservation diagnostic.
  [[nodiscard]] double path_probability_sum() const noexcept;

  // Deterministic Monte-Carlo estimate using one sampled branch path per round.
  [[nodiscard]] double monte_carlo_expected(std::size_t samples,
                                            std::uint64_t seed = 0x5eeda11ULL) const;

 private:
  std::vector<Node> nodes_;
  std::vector<std::vector<NodeId>> children_;
  std::size_t depth_{0};

  [[nodiscard]] double expected_from(NodeId id) const noexcept;
  [[nodiscard]] double path_sum_from(NodeId id, double prefix) const noexcept;
  [[nodiscard]] std::size_t sample_once(std::mt19937_64& generator) const;
};

struct HardwareProfile {
  double gpu_gbps{900.0};
  double nvme_gbps{6.0};
  double vram_hit_rate{0.80};
  double draft_alpha{0.80};
  std::size_t expert_count{64};
  double zipf_exponent{1.10};
  double expert_bytes{16.0 * 1024.0 * 1024.0};
  double gpu_work_gb_per_node{0.0012};
  double memory_bytes_per_node{1.25 * 1024.0 * 1024.0};
  double vram_capacity_bytes{8.0 * 1024.0 * 1024.0 * 1024.0};
  double micro_wave_split_seconds{0.000012};
};

class RoundCostModel {
 public:
  [[nodiscard]] static double expected_unique_experts(std::size_t samples,
                                                       const HardwareProfile& profile);
  [[nodiscard]] static double round_time(const Topology& topology,
                                         const HardwareProfile& profile);
};

struct Candidate {
  Topology topology;
  bool is_chain{false};
  std::vector<std::size_t> branching_factors;
  double expected_tokens{0.0};
  double round_seconds{0.0};
  double throughput_tokens_per_second{0.0};
};

struct OptimizationResult {
  Candidate best;
  std::vector<Candidate> candidates;
};

class TopologyOptimizer {
 public:
  [[nodiscard]] OptimizationResult optimize(const HardwareProfile& profile) const;
};

}  // namespace report_engine
