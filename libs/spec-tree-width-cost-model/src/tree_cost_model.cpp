#include "report_engine/tree_cost_model.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>

namespace report_engine {
namespace {

constexpr double kProbabilityTolerance = 1.0e-9;

void validate_probability(double value, const char* name) {
  if (!std::isfinite(value) || value < 0.0 || value > 1.0) {
    throw std::invalid_argument(name);
  }
}

double unit_uniform(std::mt19937_64& generator) {
  return std::generate_canonical<double, 53>(generator);
}

void validate_profile(const HardwareProfile& profile) {
  if (!std::isfinite(profile.gpu_gbps) || profile.gpu_gbps <= 0.0 ||
      !std::isfinite(profile.nvme_gbps) || profile.nvme_gbps <= 0.0 ||
      !std::isfinite(profile.vram_hit_rate) || profile.vram_hit_rate < 0.0 ||
      profile.vram_hit_rate > 1.0 || profile.expert_count == 0 ||
      !std::isfinite(profile.zipf_exponent) || profile.zipf_exponent <= 0.0 ||
      !std::isfinite(profile.expert_bytes) || profile.expert_bytes < 0.0 ||
      !std::isfinite(profile.gpu_work_gb_per_node) || profile.gpu_work_gb_per_node < 0.0 ||
      !std::isfinite(profile.memory_bytes_per_node) || profile.memory_bytes_per_node < 0.0 ||
      !std::isfinite(profile.vram_capacity_bytes) || profile.vram_capacity_bytes <= 0.0 ||
      !std::isfinite(profile.micro_wave_split_seconds) || profile.micro_wave_split_seconds < 0.0) {
    throw std::invalid_argument("invalid hardware profile");
  }
}

Candidate score_candidate(Topology topology, bool is_chain,
                          std::vector<std::size_t> branching,
                          const HardwareProfile& profile) {
  Candidate candidate{std::move(topology), is_chain, std::move(branching)};
  candidate.expected_tokens = candidate.topology.expected_accepted_tokens();
  candidate.round_seconds = RoundCostModel::round_time(candidate.topology, profile);
  candidate.throughput_tokens_per_second =
      candidate.round_seconds > 0.0
          ? candidate.expected_tokens / candidate.round_seconds
          : std::numeric_limits<double>::infinity();
  return candidate;
}

}  // namespace

Topology Topology::from_nodes(std::vector<Node> nodes) {
  if (nodes.empty() || nodes.size() > kMaxNodes) {
    throw std::invalid_argument("topology must contain between one and sixteen nodes");
  }
  if (nodes.front().parent != kNoParent ||
      std::abs(nodes.front().branch_probability - 1.0) > kProbabilityTolerance) {
    throw std::invalid_argument("root must have parent kNoParent and branch probability one");
  }

  Topology topology;
  topology.nodes_ = std::move(nodes);
  topology.children_.resize(topology.nodes_.size());
  for (NodeId id = 0; id < topology.nodes_.size(); ++id) {
    const Node& current = topology.nodes_[id];
    validate_probability(current.acceptance_probability, "invalid acceptance probability");
    validate_probability(current.branch_probability, "invalid branch probability");
    if (id != 0) {
      if (current.parent >= id) {
        throw std::invalid_argument("parents must precede children");
      }
      topology.children_[current.parent].push_back(id);
    }
  }

  topology.depth_ = 1;
  for (NodeId id = 0; id < topology.nodes_.size(); ++id) {
    const Node& current = topology.nodes_[id];
    if (id != 0) {
      std::size_t depth = 1;
      NodeId parent = current.parent;
      while (parent != 0) {
        parent = topology.nodes_[parent].parent;
        ++depth;
      }
      topology.depth_ = std::max(topology.depth_, depth + 1);
    }
  }
  for (const auto& children : topology.children_) {
    if (children.empty()) {
      continue;
    }
    const double sum = std::accumulate(
        children.begin(), children.end(), 0.0,
        [&topology](double value, NodeId child) {
          return value + topology.nodes_[child].branch_probability;
        });
    if (std::abs(sum - 1.0) > kProbabilityTolerance) {
      throw std::invalid_argument("child branch probabilities must sum to one");
    }
  }
  return topology;
}

Topology Topology::chain(std::size_t token_count, double acceptance_probability) {
  if (token_count == 0 || token_count > kMaxNodes) {
    throw std::invalid_argument("chain length must be between one and sixteen");
  }
  validate_probability(acceptance_probability, "invalid acceptance probability");
  std::vector<Node> nodes;
  nodes.reserve(token_count);
  nodes.push_back(Node{kNoParent, 1.0, acceptance_probability});
  for (std::size_t id = 1; id < token_count; ++id) {
    nodes.push_back(Node{id - 1, 1.0, acceptance_probability});
  }
  return from_nodes(std::move(nodes));
}

Topology Topology::tree(const std::vector<std::size_t>& branching_factors,
                        const std::vector<double>& acceptance_by_level) {
  if (branching_factors.empty() ||
      acceptance_by_level.size() != branching_factors.size() + 1) {
    throw std::invalid_argument("tree levels and acceptance probabilities have incompatible sizes");
  }
  for (std::size_t branching : branching_factors) {
    if (branching == 0) {
      throw std::invalid_argument("branching factors must be positive");
    }
  }
  for (double probability : acceptance_by_level) {
    validate_probability(probability, "invalid acceptance probability");
  }

  std::vector<Node> nodes;
  nodes.reserve(kMaxNodes);
  nodes.push_back(Node{kNoParent, 1.0, acceptance_by_level.front()});
  std::vector<NodeId> frontier{0};
  for (std::size_t level = 0; level < branching_factors.size(); ++level) {
    const std::size_t branching = branching_factors[level];
    if (frontier.size() > kMaxNodes / branching ||
        nodes.size() + frontier.size() * branching > kMaxNodes) {
      throw std::invalid_argument("tree contains more than sixteen nodes");
    }
    std::vector<NodeId> next;
    next.reserve(frontier.size() * branching);
    const double branch_probability = 1.0 / static_cast<double>(branching);
    for (NodeId parent : frontier) {
      for (std::size_t child = 0; child < branching; ++child) {
        const NodeId id = nodes.size();
        nodes.push_back(Node{parent, branch_probability, acceptance_by_level[level + 1]});
        next.push_back(id);
      }
    }
    frontier = std::move(next);
  }
  return from_nodes(std::move(nodes));
}

const Node& Topology::node(NodeId id) const {
  if (id >= nodes_.size()) {
    throw std::out_of_range("node id out of range");
  }
  return nodes_[id];
}

std::span<const NodeId> Topology::children(NodeId id) const {
  if (id >= children_.size()) {
    throw std::out_of_range("node id out of range");
  }
  return children_[id];
}

double Topology::expected_from(NodeId id) const noexcept {
  const Node& current = nodes_[id];
  double continuation = 0.0;
  for (NodeId child : children_[id]) {
    continuation += nodes_[child].branch_probability * expected_from(child);
  }
  return current.acceptance_probability * (1.0 + continuation);
}

double Topology::expected_accepted_tokens() const noexcept {
  return nodes_.empty() ? 0.0 : expected_from(0);
}

double Topology::path_sum_from(NodeId id, double prefix) const noexcept {
  if (children_[id].empty()) {
    return prefix;
  }
  double sum = 0.0;
  for (NodeId child : children_[id]) {
    sum += path_sum_from(child, prefix * nodes_[child].branch_probability);
  }
  return sum;
}

double Topology::path_probability_sum() const noexcept {
  return nodes_.empty() ? 0.0 : path_sum_from(0, 1.0);
}

std::size_t Topology::sample_once(std::mt19937_64& generator) const {
  if (nodes_.empty()) {
    return 0;
  }
  NodeId current = 0;
  std::size_t accepted = 0;
  for (;;) {
    if (unit_uniform(generator) >= nodes_[current].acceptance_probability) {
      return accepted;
    }
    ++accepted;
    const auto children_span = children_[current];
    if (children_span.empty()) {
      return accepted;
    }
    const double draw = unit_uniform(generator);
    double cumulative = 0.0;
    current = children_span.back();
    for (NodeId child : children_span) {
      cumulative += nodes_[child].branch_probability;
      if (draw < cumulative) {
        current = child;
        break;
      }
    }
  }
}

double Topology::monte_carlo_expected(std::size_t samples, std::uint64_t seed) const {
  if (samples == 0) {
    throw std::invalid_argument("sample count must be positive");
  }
  std::mt19937_64 generator(seed);
  long double total = 0.0L;
  for (std::size_t sample = 0; sample < samples; ++sample) {
    total += static_cast<long double>(sample_once(generator));
  }
  return static_cast<double>(total / static_cast<long double>(samples));
}

double RoundCostModel::expected_unique_experts(std::size_t samples,
                                                const HardwareProfile& profile) {
  validate_profile(profile);
  if (samples == 0) {
    return 0.0;
  }
  long double normalization = 0.0L;
  for (std::size_t expert = 1; expert <= profile.expert_count; ++expert) {
    normalization += std::pow(static_cast<long double>(expert), -profile.zipf_exponent);
  }
  long double unique = 0.0L;
  for (std::size_t expert = 1; expert <= profile.expert_count; ++expert) {
    const long double probability =
        std::pow(static_cast<long double>(expert), -profile.zipf_exponent) / normalization;
    unique += 1.0L - std::pow(1.0L - probability, static_cast<long double>(samples));
  }
  return static_cast<double>(unique);
}

double RoundCostModel::round_time(const Topology& topology,
                                  const HardwareProfile& profile) {
  validate_profile(profile);
  if (topology.node_count() == 0) {
    throw std::invalid_argument("cannot cost an empty topology");
  }
  const double nodes = static_cast<double>(topology.node_count());
  const double unique = expected_unique_experts(topology.node_count(), profile);
  const double gpu_compute = nodes * profile.gpu_work_gb_per_node / profile.gpu_gbps;
  const double memory = nodes * profile.memory_bytes_per_node /
                        (profile.gpu_gbps * 1.0e9);
  const double nvme = unique * profile.expert_bytes * (1.0 - profile.vram_hit_rate) /
                      (profile.nvme_gbps * 1.0e9);
  const double working_set = nodes * profile.memory_bytes_per_node +
                             unique * profile.expert_bytes * profile.vram_hit_rate;
  const double waves = std::ceil(working_set / profile.vram_capacity_bytes);
  const double split_penalty =
      std::max(0.0, waves - 1.0) * profile.micro_wave_split_seconds;
  return gpu_compute + memory + nvme + split_penalty;
}

OptimizationResult TopologyOptimizer::optimize(const HardwareProfile& profile) const {
  validate_profile(profile);
  validate_probability(profile.draft_alpha, "invalid draft alpha");

  OptimizationResult result;
  result.candidates.reserve(96);
  for (std::size_t count = 1; count <= Topology::kMaxNodes; ++count) {
    result.candidates.push_back(
        score_candidate(Topology::chain(count, profile.draft_alpha), true, {}, profile));
  }

  std::function<void(const std::vector<std::size_t>&, std::size_t, std::size_t)> add_trees;
  add_trees = [&](const std::vector<std::size_t>& shape, std::size_t node_count,
                  std::size_t frontier) {
    if (!shape.empty()) {
      std::vector<double> acceptance(shape.size() + 1, profile.draft_alpha);
      for (std::size_t level = 1; level < acceptance.size(); ++level) {
        const double diversity =
            1.0 + 0.12 * std::log2(static_cast<double>(shape[level - 1]));
        acceptance[level] = std::clamp(profile.draft_alpha * diversity, 0.0, 1.0);
      }
      result.candidates.push_back(
          score_candidate(Topology::tree(shape, acceptance), false, shape, profile));
    }
    for (std::size_t branching = 2; branching <= Topology::kMaxNodes; ++branching) {
      if (frontier > Topology::kMaxNodes / branching) {
        break;
      }
      const std::size_t next_count = node_count + frontier * branching;
      if (next_count > Topology::kMaxNodes) {
        break;
      }
      auto next_shape = shape;
      next_shape.push_back(branching);
      add_trees(next_shape, next_count, frontier * branching);
    }
  };
  add_trees({}, 1, 1);

  if (result.candidates.empty()) {
    throw std::logic_error("optimizer generated no candidates");
  }
  result.best = result.candidates.front();
  for (const Candidate& candidate : result.candidates) {
    if (candidate.throughput_tokens_per_second >
        result.best.throughput_tokens_per_second) {
      result.best = candidate;
    }
  }
  return result;
}

}  // namespace report_engine
