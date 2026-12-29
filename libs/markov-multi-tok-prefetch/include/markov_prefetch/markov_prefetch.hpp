// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace markov_prefetch {

using Expert = std::uint16_t;
using Layer = std::uint32_t;
using Experts = std::span<const Expert>;

struct ModelConfig {
    Layer layers;
    std::uint32_t experts;
    std::uint32_t top_r;
    double decay = 0.95; // Retained weight per observation of a source expert.
};

struct Candidate {
    Layer target;
    Expert expert;
    double probability;
    bool operator==(const Candidate&) const = default;
};

class Predictor {
public:
    explicit Predictor(ModelConfig config);
    const ModelConfig& config() const noexcept { return config_; }

    // One token's paired routes. Each side must contain distinct IDs.
    void observe(Layer source, unsigned distance, Experts from, Experts to);

    // 'active' is the concatenation of all token routes. Repeated IDs count once.
    // A nonzero byte in blocked excludes the corresponding target expert.
    // The returned storage is reused by the next rank() on this instance.
    std::span<const Candidate> rank(
        Layer source, unsigned distance, Experts active,
        std::size_t limit = (std::numeric_limits<std::size_t>::max)(),
        std::span<const std::uint8_t> blocked = {});

private:
    struct Row {
        double weight = 0;
        std::uint32_t used = 0;
    };
    struct Entry {
        double hits;
        Expert expert;
    };
    std::size_t base(Layer source, unsigned distance) const;
    void update(std::size_t index, Experts to);

    ModelConfig config_;
    std::uint32_t stride_;
    std::vector<Row> rows_;
    std::vector<Entry> entries_;
    std::vector<std::uint8_t> marks_;
    std::vector<double> log_miss_;
    std::vector<Candidate> ranked_;
};

enum class Lookahead { one, two, both };
enum class Residency : std::uint8_t { none, ram, vram };

struct ScheduleConfig {
    std::uint32_t max_prefetch_experts_per_layer = 8;
    double min_prob_threshold = 0.1;
    Lookahead lookahead = Lookahead::both;
    std::uint64_t bytes_per_expert = 1u << 20;
    std::uint64_t max_prefetch_bytes_per_layer = (std::numeric_limits<std::uint64_t>::max)();
    double miss_stall_ms = 1.0;
    double layer_time_ms = 0.5;
    double waste_penalty_ms = 0.0; // Exposed contention per unused transfer.
};

struct Request {
    Candidate candidate;
    Layer issued_at;
    bool operator==(const Request&) const = default;
};

struct Metrics {
    std::uint64_t nonresident_demands = 0;
    std::uint64_t issued = 0;
    std::uint64_t prefetch_hits = 0;
    std::uint64_t unused = 0;
    std::uint64_t cancelled = 0;
    std::uint64_t useful_bytes = 0;
    std::uint64_t wasted_bytes = 0;
    double baseline_stall_ms = 0;
    double stall_saved_ms = 0;
    double waste_stall_ms = 0;

    double hit_rate() const noexcept;
    double net_stall_reduction() const noexcept;
    bool operator==(const Metrics&) const = default;
};

class Scheduler {
public:
    Scheduler(const Predictor& predictor, ScheduleConfig config);
    void set_residency(Layer layer, Expert expert, Residency value);

    // Layers strictly increase until finish_batch(). Resolves current demand,
    // returns cancellations for skipped targets and remembers active for schedule().
    std::span<const Request> begin_layer(Layer layer, Experts active);
    // Returns just the newly issued requests. Repeated calls share the layer cap.
    std::span<const Request> schedule(Predictor& predictor);
    // Cancel all unresolved requests. Metrics and residency persist across batches.
    std::span<const Request> finish_batch();

    // Request spans remain valid until the next begin_layer() or finish_batch().
    std::span<const Request> pending() const noexcept;
    const Metrics& metrics() const noexcept { return metrics_; }

private:
    std::span<const Request> resolve(Layer layer);

    ScheduleConfig config_;
    Layer layers_;
    std::uint32_t experts_;
    std::uint32_t budget_;
    Layer current_;
    std::size_t issued_here_ = 0;
    std::size_t pending_count_ = 0;
    std::size_t active_count_ = 0;
    Metrics metrics_;
    std::vector<std::uint8_t> flags_;
    std::vector<std::uint32_t> outstanding_;
    std::vector<std::uint8_t> demanded_;
    std::vector<Expert> active_;
    std::vector<Request> requests_;
    std::vector<Request> cancelled_;
    std::vector<Candidate> choices_;
};

} // namespace markov_prefetch
