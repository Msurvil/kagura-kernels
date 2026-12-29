#include "spec_draft/profiler.hpp"
#include "counters.hpp"

#include <algorithm>
#include <stdexcept>

namespace spec_draft {

using detail::ratio;

bool Config::valid() const noexcept {
    return baseline_us != 0 && window_rounds != 0 && window_rounds <= max_window &&
           drift_threshold > 0.0 && drift_threshold <= 1.0;
}

double Timings::share(std::uint64_t component_us) const noexcept {
    return ratio(component_us, total_us());
}

double Totals::mean_committed() const noexcept { return ratio(committed(), rounds); }
double Totals::accepted_fraction() const noexcept { return ratio(accepted, drafted); }
double Totals::alpha() const noexcept { return ratio(accepted, accepted + rejections); }
double Totals::tokens_per_second() const noexcept {
    return 1'000'000.0 * ratio(committed(), time.total_us());
}
double Totals::speedup(std::uint64_t baseline_us) const noexcept {
    return static_cast<double>(baseline_us) * ratio(committed(), time.total_us());
}

double Position::alpha() const noexcept { return ratio(accepted, reached); }
double Position::survival() const noexcept { return ratio(accepted, offered); }

RoundProfiler::RoundProfiler(Config config) : config_(config) {
    if (!config.valid()) throw std::invalid_argument("Invalid profiler configuration");
}

bool RoundProfiler::valid_tag(std::string_view tag) noexcept {
    return tag.size() <= max_tag_bytes && std::all_of(tag.begin(), tag.end(), [](char ch) {
        return ch >= ' ' && ch <= '~';
    });
}

Phase& RoundProfiler::add_phase(std::string_view tag) noexcept {
    auto& phase = phases_[phase_count_++];
    phase.size = tag.size();
    if (!tag.empty()) std::copy_n(tag.data(), tag.size(), phase.name.data());
    return phase;
}

Status RoundProfiler::ingest(const Round& r) noexcept {
    if (r.draft_len > max_depth) return Status::invalid_depth;
    if (r.accepted_len > r.draft_len) return Status::invalid_acceptance;
    if (!valid_tag(r.phase_tag)) return Status::invalid_tag;
    const Totals increment{1, r.draft_len, r.accepted_len, r.accepted_len < r.draft_len,
                           {r.t_draft_us, r.t_verify_us, r.t_io_us, r.t_rollback_us}};
    if (!detail::fits(totals_, increment)) return Status::overflow;

    std::size_t index = 0;
    while (index < phase_count_ && phases_[index].tag() != r.phase_tag) ++index;
    if (index == max_phases) return Status::phase_limit;
    if (index == phase_count_) add_phase(r.phase_tag);

    detail::add(totals_, increment);
    detail::add(phases_[index].totals, increment);
    detail::add(depth_[r.draft_len], increment);
    detail::add(length_[r.accepted_len], increment);
    largest_k_ = std::max(largest_k_, r.draft_len);
    slide({static_cast<std::uint16_t>(r.draft_len), static_cast<std::uint16_t>(r.accepted_len)},
          totals_.rounds);
    return Status::ok;
}

Analysis RoundProfiler::analyze() const noexcept {
    Analysis result{};
    result.fitted_alpha = totals_.alpha();
    // A successful i-th token implies K >= i. A failed i-th token
    // belongs to exactly one bucket, A = i - 1 with A < K.
    std::uint64_t offered = 0;
    std::uint64_t accepted = 0;
    for (auto i = largest_k_; i > 0; --i) {
        offered += depth_[i].rounds;
        accepted += length_[i].rounds;
        const auto reached = accepted + length_[i - 1].rejections;
        result.positions[i] = {offered, reached, accepted, 0.0};
    }
    double power = 1.0;
    result.geometric_mean_committed = totals_.rounds ? 1.0 : 0.0;
    for (std::size_t i = 1; i <= largest_k_; ++i) {
        power *= result.fitted_alpha;
        auto& position = result.positions[i];
        position.geometric_survival = power;
        result.geometric_mean_committed += power * ratio(position.offered, totals_.rounds);
    }
    return result;
}

void RoundProfiler::Window::replace(Sample outgoing, Sample incoming) noexcept {
    accepted -= outgoing.a;
    accepted += incoming.a;
    trials -= outgoing.a + (outgoing.a < outgoing.k);
    trials += incoming.a + (incoming.a < incoming.k);
}

void RoundProfiler::slide(Sample sample, std::uint64_t round_number) noexcept {
    const auto width = config_.window_rounds;
    const auto slot = static_cast<std::size_t>((round_number - 1) % (2 * width));
    const auto middle = ring_[(slot + width) % (2 * width)];
    previous_.replace(ring_[slot], middle);
    recent_.replace(middle, sample);
    ring_[slot] = sample;

    const auto last = drift_.direction;
    drift_.direction = Direction::steady;
    drift_.ready = round_number >= 2 * width && previous_.trials && recent_.trials;
    drift_.previous_alpha = ratio(previous_.accepted, previous_.trials);
    drift_.recent_alpha = ratio(recent_.accepted, recent_.trials);
    drift_.delta = 0.0;
    if (!drift_.ready) return;

    // Cross products fit exactly in a double at the supported window size.
    const double difference = static_cast<double>(recent_.accepted * previous_.trials)
                            - static_cast<double>(previous_.accepted * recent_.trials);
    drift_.delta = difference / static_cast<double>(previous_.trials * recent_.trials);
    if (drift_.delta >= config_.drift_threshold) drift_.direction = Direction::rise;
    if (drift_.delta <= -config_.drift_threshold) drift_.direction = Direction::fall;
    if (drift_.direction != last && drift_.direction != Direction::steady) {
        if (drift_.direction == Direction::rise) ++drift_.rises;
        else ++drift_.falls;
        drift_.last_change_round = round_number;
    }
}

} // namespace spec_draft
