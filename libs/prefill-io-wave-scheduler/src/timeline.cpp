#include "prefill_io/timeline.hpp"

#include <algorithm>
#include <functional>
#include <limits>

namespace prefill_io {
namespace {

using Tick = std::uint64_t;
constexpr auto last_tick = std::numeric_limits<Tick>::max();

// Split the quotient and round the fractional microsecond up to a ns.
bool transfer_end(Tick start, std::uint64_t bytes, std::uint32_t rate,
                  std::uint32_t latency, Tick& end) noexcept {
    const Tick whole = bytes / rate;
    const Tick extra = latency + ((bytes % rate) * 1000 + rate - 1) / rate;
    if (extra > last_tick - start || whole > (last_tick - start - extra) / 1000) {
        return false;
    }
    end = start + whole * 1000 + extra;
    return true;
}

// Advance only to events that can unblock the next submission. Copies
// retire in order, whereas reads may complete in any order.
class Simulation {
public:
    Simulation(const WaveScheduler& plan, Timing timing, Policy policy,
               std::span<ExpertTimes> times, std::span<Tick> ends,
               std::span<std::size_t> staged) noexcept
        : experts_(plan.experts()), limits_(plan.limits()), timing_(timing),
          policy_(policy), times_(times), ends_(ends), staged_(staged) {}

    Status schedule(std::size_t id, Tick earliest = 0) noexcept {
        const auto& expert = experts_[id];
        const auto tier = classify(expert);
        auto& event = times_[id];
        Tick ready = policy_ == Policy::Sequential ? metrics.makespan_ns : earliest;
        if (tier == Residency::StorageCold) {
            const auto result = read(id, ready);
            if (result != Status::Ok) {
                return result;
            }
            ready = event.read_end_ns;
        }
        if (tier != Residency::VramResident) {
            event.h2d_start_ns = std::max(copy_free_, ready);
            if (!transfer_end(event.h2d_start_ns, expert.bytes, timing_.h2d_bytes_per_us,
                              timing_.h2d_latency_ns, event.h2d_end_ns)) {
                return Status::TimeOverflow;
            }
            copy_free_ = ready = event.h2d_end_ns;
        }
        event.compute_start_ns = std::max(metrics.makespan_ns, ready);
        const auto busy = static_cast<Tick>(expert.tok_cnt) * timing_.compute_ns_per_token;
        if (busy > last_tick - event.compute_start_ns) {
            return Status::TimeOverflow;
        }
        event.compute_end_ns = event.compute_start_ns + busy;
        metrics.makespan_ns = event.compute_end_ns;
        metrics.gpu_busy_ns += busy;
        return Status::Ok;
    }

    Metrics metrics{};

private:
    Status read(std::size_t id, Tick earliest) noexcept {
        const auto bytes = experts_[id].bytes;
        issue_ = std::max(issue_, earliest);
        if (depth_ == limits_.max_qd) {
            issue_ = std::max(issue_, ends_[0]);
        }
        // Waves supply a precomputed copy dependency. The ID-order
        // control needs to calculate its own staging stalls.
        while (head_ < tail_) {
            const auto prior = staged_[head_];
            const auto done = times_[prior].h2d_end_ns;
            if (done > issue_) {
                if (policy_ != Policy::IdPrefetch ||
                    bytes <= limits_.max_staging_bytes - held_) {
                    break;
                }
                issue_ = done;
            }
            held_ -= experts_[prior].bytes;
            ++head_;
        }
        if (bytes > limits_.max_staging_bytes - held_) {
            return Status::StagingTooSmall;
        }
        while (depth_ != 0 && ends_[0] <= issue_) {
            std::pop_heap(ends_.data(), ends_.data() + depth_, std::greater<>{});
            --depth_;
        }
        auto& event = times_[id];
        event.read_start_ns = issue_;
        if (!transfer_end(issue_, bytes, timing_.read_bytes_per_us,
                          timing_.read_latency_ns, event.read_end_ns)) {
            return Status::TimeOverflow;
        }
        ends_[depth_++] = event.read_end_ns;
        std::push_heap(ends_.data(), ends_.data() + depth_, std::greater<>{});
        staged_[tail_++] = id;
        held_ += bytes;
        metrics.peak_staging_bytes = std::max(metrics.peak_staging_bytes, held_);
        metrics.peak_qd = std::max(metrics.peak_qd, depth_);
        return Status::Ok;
    }

    std::span<const Expert> experts_;
    Limits limits_;
    Timing timing_;
    Policy policy_;
    std::span<ExpertTimes> times_;
    std::span<Tick> ends_;
    std::span<std::size_t> staged_;
    Tick issue_{}, copy_free_{};
    std::size_t depth_{}, head_{}, tail_{};
    std::uint64_t held_{};
};

} // namespace

TimelineEvaluator::TimelineEvaluator(std::size_t max_experts)
    : times_(max_experts), read_ends_(max_experts), staged_ids_(max_experts) {}

Status TimelineEvaluator::evaluate(const WaveScheduler& plan, Timing timing,
                                   Policy policy) noexcept {
    layer_size_ = 0;
    metrics_ = {};
    if (plan.status() != Status::Ok) {
        return plan.status();
    }
    const auto experts = plan.experts();
    if (experts.size() > times_.size()) {
        return Status::CapacityExceeded;
    }
    if (timing.compute_ns_per_token == 0 || timing.read_bytes_per_us == 0 ||
        timing.h2d_bytes_per_us == 0) {
        return Status::InvalidTiming;
    }

    std::fill_n(times_.begin(), experts.size(), ExpertTimes{});
    Simulation run(plan, timing, policy, times_, read_ends_, staged_ids_);
    if (policy == Policy::Waves) {
        const auto order = plan.compute_order();
        const auto cold = plan.cold_order();
        for (const auto id : order.first(order.size() - cold.size())) {
            const auto status = run.schedule(id);
            if (status != Status::Ok) {
                return status;
            }
        }
        for (const auto& wave : plan.waves()) {
            const Tick earliest = wave.after_copies == 0 ? 0 :
                times_[cold[wave.after_copies - 1]].h2d_end_ns;
            for (const auto id : cold.subspan(wave.first, wave.count)) {
                const auto status = run.schedule(id, earliest);
                if (status != Status::Ok) {
                    return status;
                }
            }
        }
    } else {
        for (std::size_t id = 0; id < experts.size(); ++id) {
            if (experts[id].tok_cnt != 0) {
                const auto status = run.schedule(id);
                if (status != Status::Ok) {
                    return status;
                }
            }
        }
    }
    metrics_ = run.metrics;
    layer_size_ = experts.size();
    return Status::Ok;
}

} // namespace prefill_io
