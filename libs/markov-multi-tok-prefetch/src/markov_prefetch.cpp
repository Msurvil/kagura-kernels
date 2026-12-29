// SPDX-License-Identifier: MIT
#include "markov_prefetch/markov_prefetch.hpp"
#include "detail.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace markov_prefetch {
namespace {

constexpr std::uint8_t in_flight = 4;

bool better(const Candidate& a, const Candidate& b) {
    if (a.probability != b.probability) return a.probability > b.probability;
    if (a.target != b.target) return a.target < b.target;
    return a.expert < b.expert;
}

void validate_ids(Experts ids, std::uint32_t experts) {
    for (const Expert id : ids)
        if (id >= experts) throw std::out_of_range("expert out of range");
}

} // namespace

Predictor::Predictor(ModelConfig config) : config_(config) {
    const auto [layers, experts, top_r, decay] = config_;
    if (!layers || !experts || experts > 65536 || !top_r || top_r > experts ||
        !(decay > 0 && decay <= 1))
        throw std::invalid_argument("invalid model dimensions or decay");

    // Only allocate legal edges. In addition to the R winners we retain one
    // challenger per truncated row so a recurring newcomer can accumulate mass.
    stride_ = (std::min)(experts, top_r + 1);
    const auto edges = layers > 1 ? detail::product(layers - 1, 2) - 1 : 0;
    const auto rows = detail::product(edges, experts);
    const auto entries = detail::product(rows, stride_);
    rows_.resize(rows);
    entries_.resize(entries);
    marks_.resize(experts);
    log_miss_.resize(experts);
    ranked_.resize(experts);
}

std::size_t Predictor::base(Layer source, unsigned distance) const {
    if (source >= config_.layers || (distance != 1 && distance != 2) ||
        distance >= config_.layers - source)
        throw std::out_of_range("invalid transition");
    const std::size_t offset = distance == 1 ? 0 : config_.layers - 1;
    return (offset + source) * config_.experts;
}

void Predictor::observe(Layer source, unsigned distance, Experts from, Experts to) {
    const auto first = base(source, distance);
    const auto mark_set = [this](Experts ids) {
        if (ids.empty() || ids.size() > config_.experts)
            throw std::invalid_argument("invalid token route size");
        std::fill(marks_.begin(), marks_.end(), 0);
        for (const Expert id : ids) {
            if (id >= config_.experts) throw std::out_of_range("expert out of range");
            if (marks_[id]) throw std::invalid_argument("duplicate expert in token route");
            marks_[id] = 1;
        }
    };
    mark_set(from);
    mark_set(to);
    for (const Expert id : from) update(first + id, to);
}

void Predictor::update(std::size_t index, Experts to) {
    Row& row = rows_[index];
    Entry* const entries = entries_.data() + index * stride_;
    row.weight = row.weight * config_.decay + 1.0;
    // Update every match before eviction, independent of the order of 'to'.
    for (std::uint32_t i = 0; i < row.used; ++i) {
        Entry& entry = entries[i];
        entry.hits *= config_.decay;
        if (marks_[entry.expert]) {
            entry.hits += 1.0;
            marks_[entry.expert] = 2;
        }
    }
    const auto weaker = [](const Entry& a, const Entry& b) {
        return a.hits != b.hits ? a.hits < b.hits : a.expert > b.expert;
    };
    const auto weakest_last = [&] {
        auto* last = entries + row.used - 1;
        auto* weakest = std::min_element(entries, last + 1, weaker);
        std::swap(*weakest, *last);
    };
    if (row.used > config_.top_r) weakest_last();
    for (const Expert id : to) {
        if (marks_[id] == 1) {
            // A singleton must beat the challenger too. Otherwise a noisy
            // coactivation can erase a frequent newcomer's progress every step.
            const Entry newcomer{1.0, id};
            if (row.used == stride_ && !weaker(entries[row.used - 1], newcomer)) continue;
            if (row.used < stride_) ++row.used;
            // Evicted counts are discarded, never credited to the new ID.
            entries[row.used - 1] = newcomer;
            if (row.used > config_.top_r) weakest_last();
        }
        marks_[id] = 1;
    }
}

std::span<const Candidate> Predictor::rank(
    Layer source, unsigned distance, Experts active, std::size_t limit,
    std::span<const std::uint8_t> blocked) {
    const auto first = base(source, distance);
    if (!blocked.empty() && blocked.size() != config_.experts)
        throw std::invalid_argument("invalid exclusion mask size");
    std::fill(marks_.begin(), marks_.end(), 0);
    std::fill(log_miss_.begin(), log_miss_.end(), 0.0);
    for (const Expert id : active) {
        if (id >= config_.experts) throw std::out_of_range("expert out of range");
        if (marks_[id]) continue;
        marks_[id] = 1;
        const auto index = first + id;
        const Row& row = rows_[index];
        const auto count = (std::min)(row.used, config_.top_r);
        for (std::uint32_t i = 0; i < count; ++i) {
            const auto& [hits, expert] = entries_[index * stride_ + i];
            if (!blocked.empty() && blocked[expert]) continue;
            // Denominator counts source observations, not individual target IDs.
            const double p = hits / row.weight;
            if (p >= 1.0)
                log_miss_[expert] = -std::numeric_limits<double>::infinity();
            else
                log_miss_[expert] += std::log1p(-p);
        }
    }

    std::size_t count = 0;
    for (std::uint32_t id = 0; id < config_.experts; ++id) {
        if (log_miss_[id] < 0)
            ranked_[count++] = {source + distance, static_cast<Expert>(id),
                                -std::expm1(log_miss_[id])};
    }
    limit = (std::min)(count, limit);
    auto* const start = ranked_.data();
    std::partial_sort(start, start + limit, start + count, better);
    return {start, limit};
}

double Metrics::hit_rate() const noexcept {
    return nonresident_demands ? static_cast<double>(prefetch_hits) /
                                     static_cast<double>(nonresident_demands) : 0.0;
}

double Metrics::net_stall_reduction() const noexcept {
    return baseline_stall_ms > 0 ? (stall_saved_ms - waste_stall_ms) / baseline_stall_ms : 0.0;
}

Scheduler::Scheduler(const Predictor& predictor, ScheduleConfig config)
    : config_(config), layers_(predictor.config().layers), experts_(predictor.config().experts),
      current_(layers_) {
    const auto valid_time = [](double t) { return std::isfinite(t) && t >= 0; };
    if (!(config.min_prob_threshold >= 0 && config.min_prob_threshold <= 1) ||
        !config.bytes_per_expert || !valid_time(config.miss_stall_ms) ||
        !valid_time(config.layer_time_ms) || !valid_time(config.waste_penalty_ms))
        throw std::invalid_argument("invalid schedule configuration");

    const auto count_cap = (std::min)(experts_, config.max_prefetch_experts_per_layer);
    const auto byte_cap = config.max_prefetch_bytes_per_layer / config.bytes_per_expert;
    budget_ = static_cast<std::uint32_t>((std::min<std::uint64_t>)(count_cap, byte_cap));
    flags_.resize(detail::product(layers_, experts_));
    outstanding_.resize(layers_);
    demanded_.resize(experts_);
    active_.resize(experts_);
    // After resolving L, only L+1 and L+2 can have outstanding requests.
    requests_.resize(2 * budget_);
    cancelled_.resize(2 * budget_);
    choices_.resize(2 * budget_);
}

void Scheduler::set_residency(Layer layer, Expert expert, Residency value) {
    if (layer >= layers_ || expert >= experts_) throw std::out_of_range("invalid residency key");
    auto& flags = flags_[static_cast<std::size_t>(layer) * experts_ + expert];
    flags = static_cast<std::uint8_t>((flags & in_flight) | static_cast<std::uint8_t>(value));
}

std::span<const Request> Scheduler::pending() const noexcept {
    return {requests_.data(), pending_count_};
}

std::span<const Request> Scheduler::begin_layer(Layer layer, Experts active) {
    if (layer >= layers_ || (current_ != layers_ && layer <= current_))
        throw std::out_of_range("expected an increasing layer within the batch");
    validate_ids(active, experts_);
    std::fill(demanded_.begin(), demanded_.end(), 0);
    active_count_ = 0;
    for (const Expert id : active) {
        if (demanded_[id]) continue;
        demanded_[id] = 1;
        active_[active_count_++] = id;
        const auto flags = flags_[static_cast<std::size_t>(layer) * experts_ + id];
        if ((flags & ~in_flight) == 0) {
            ++metrics_.nonresident_demands;
            metrics_.baseline_stall_ms += config_.miss_stall_ms;
        }
    }
    return resolve(layer);
}

std::span<const Request> Scheduler::finish_batch() {
    return resolve(layers_);
}

std::span<const Request> Scheduler::resolve(Layer layer) {
    current_ = layer;
    issued_here_ = 0;
    std::size_t kept = 0;
    std::size_t cancelled = 0;
    for (const auto& request : pending()) {
        const auto& [target, expert, probability] = request.candidate;
        if (target > layer) {
            requests_[kept++] = request;
            continue;
        }
        --outstanding_[target];
        auto& flags = flags_[static_cast<std::size_t>(target) * experts_ + expert];
        flags &= static_cast<std::uint8_t>(~in_flight);
        if (target == layer && !flags && demanded_[expert]) {
            ++metrics_.prefetch_hits;
            metrics_.useful_bytes += config_.bytes_per_expert;
            const double lead = (target - request.issued_at) * config_.layer_time_ms;
            metrics_.stall_saved_ms += (std::min)(config_.miss_stall_ms, lead);
        } else {
            metrics_.wasted_bytes += config_.bytes_per_expert;
            metrics_.waste_stall_ms += config_.waste_penalty_ms;
            if (target < layer) {
                ++metrics_.cancelled;
                cancelled_[cancelled++] = request;
            } else {
                ++metrics_.unused;
            }
        }
    }
    pending_count_ = kept;
    return {cancelled_.data(), cancelled};
}

std::span<const Request> Scheduler::schedule(Predictor& predictor) {
    if (current_ == layers_) throw std::logic_error("call begin_layer before schedule");
    if (predictor.config().layers != layers_ || predictor.config().experts != experts_)
        throw std::invalid_argument("scheduler and predictor dimensions disagree");

    const auto room = budget_ - issued_here_;
    if (!room) return {};
    std::size_t count = 0;
    for (unsigned d = 1; d <= 2 && d < layers_ - current_; ++d) {
        if ((config_.lookahead == Lookahead::one && d != 1) ||
            (config_.lookahead == Lookahead::two && d != 2)) continue;
        const auto target = current_ + d;
        const auto limit = (std::min)(room, static_cast<std::size_t>(budget_ - outstanding_[target]));
        if (!limit) continue;
        const auto blocked = std::span(flags_).subspan(static_cast<std::size_t>(target) * experts_,
                                                       experts_);
        for (const auto& candidate :
             predictor.rank(current_, d, {active_.data(), active_count_}, limit, blocked)) {
            if (candidate.probability < config_.min_prob_threshold) break;
            choices_[count++] = candidate;
        }
    }
    const auto issued = (std::min)(room, count);
    auto* const start = choices_.data();
    std::partial_sort(start, start + issued, start + count, better);
    const auto first = pending_count_;
    for (std::size_t i = 0; i < issued; ++i) {
        const auto& c = choices_[i];
        flags_[static_cast<std::size_t>(c.target) * experts_ + c.expert] |= in_flight;
        ++outstanding_[c.target];
        requests_[pending_count_++] = {c, current_};
    }
    issued_here_ += issued;
    metrics_.issued += issued;
    return pending().subspan(first);
}

} // namespace markov_prefetch
