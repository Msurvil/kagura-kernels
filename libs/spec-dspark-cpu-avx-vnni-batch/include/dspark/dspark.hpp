// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace dspark {

inline constexpr std::size_t hidden = 5120, width = 1024;
inline constexpr std::size_t max_k = 8, max_nodes = 16;
inline constexpr std::size_t min_vocab = 4096, max_vocab = 16384;
using State = std::array<float, hidden>;
using Input = std::span<const float, hidden>;

enum class Backend { automatic, scalar, avx2, vnni };
enum class Format { q8_0, iq1_s, bf16 };
bool supported(Backend backend) noexcept;
const char* name(Backend backend) noexcept;

struct ModelConfig {
    std::size_t layers = 1;
    std::size_t vocab = min_vocab;
    Format gate = Format::q8_0;
    Format up = Format::q8_0;
    Format down = Format::q8_0;
    std::uint32_t seed = 42;
};

struct PoolConfig {
    std::size_t threads = 0; // Auto uses all remaining CPUs.
    std::size_t reserve_tail_cores = 0;
};

std::vector<unsigned> available_cpus();
std::vector<unsigned> plan_affinity(std::span<const unsigned> allowed, PoolConfig config);

struct Candidate {
    int token_id = -1;
    float logit = 0;
    float probability = 0;
    float logprob = 0;
};

struct StepResult {
    std::array<Candidate, max_k> top{};
    std::size_t count = 0;
    float top1_prob() const noexcept { return top[0].probability; }
};

struct ChainOptions {
    std::size_t k = 6;
    float p_min_threshold = 0;
    float temperature = 1;
};

struct ChainResult {
    std::array<Candidate, max_k> tokens{};
    std::size_t length = 0;
    std::size_t evaluated = 0; // Includes the first rejected step.
    std::size_t skipped = 0;
    double elapsed_ms = 0;
    double estimated_saved_ms() const noexcept {
        return evaluated ? elapsed_ms * double(skipped) / double(evaluated) : 0;
    }
};

struct RolloutStats {
    std::size_t rounds = 0, accepted = 0, evaluated = 0, skipped = 0;
    double elapsed_ms = 0, estimated_saved_ms = 0;
    void add(const ChainResult& result) noexcept;
    double average_length() const noexcept {
        return rounds ? double(accepted) / double(rounds) : 0;
    }
};

struct TreeOptions {
    std::size_t branches = 2;
    std::size_t node_limit = max_nodes;
    float temperature = 1;
};

struct DraftTree {
    std::size_t size = 0;
    std::array<int, max_nodes> parent_idx{}; // -1 marks children of the implicit root.
    std::array<int, max_nodes> token_id{};
    std::array<float, max_nodes> logprob{}; // Conditional on the parent.
};

class DraftWorkspace {
public:
    explicit DraftWorkspace(PoolConfig pool = {}, Backend backend = Backend::automatic);
    ~DraftWorkspace();
    DraftWorkspace(const DraftWorkspace&) = delete;
    DraftWorkspace& operator=(const DraftWorkspace&) = delete;
    Backend backend() const noexcept;
    std::span<const unsigned> cpus() const noexcept;
    std::span<const float> logits() const noexcept; // Last evaluation, before temperature.
private:
    friend class DraftModel;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Synthetic weights are immutable. Use one workspace per concurrent caller.
class DraftModel {
public:
    explicit DraftModel(ModelConfig config = {});
    ~DraftModel();
    DraftModel(const DraftModel&) = delete;
    DraftModel& operator=(const DraftModel&) = delete;
    StepResult step(DraftWorkspace&, Input, std::size_t top_k = 1, float temperature = 1) const;
    // Condition the most recent evaluation of this model on a shortlist token.
    void next_input(const DraftWorkspace&, int token_id, State& output) const;
    ChainResult rollout_chain(DraftWorkspace&, Input, ChainOptions = {}) const;
    DraftTree rollout_tree(DraftWorkspace&, Input, TreeOptions = {}) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace dspark
