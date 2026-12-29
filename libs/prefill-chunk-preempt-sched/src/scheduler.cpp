#include "preempt_sched/scheduler.hpp"

#include <algorithm>
#include <stdexcept>
#include <tuple>

namespace preempt_sched {
namespace {

void validate(const SchedulerConfig& c, Policy policy) {
    if (policy != Policy::PrefillFirst && policy != Policy::DecodeFirstFixedChunk &&
        policy != Policy::AdaptiveDualSlo) {
        throw std::invalid_argument("unknown scheduling policy");
    }
    if (c.token_budget == 0 || c.fixed_chunk == 0 || c.step_overhead < Time::zero() ||
        c.per_decode <= Time::zero() || c.per_prefill <= Time::zero() ||
        c.ttft_guard < Time::zero() || c.max_prefill_wait < Time::zero()) {
        throw std::invalid_argument("invalid token count, cost or priority threshold");
    }
    const auto worst = std::max(c.per_decode, c.per_prefill);
    if (worst > (Time::max() - c.step_overhead) / c.token_budget) {
        throw std::invalid_argument("step cost exceeds the time representation");
    }
    if (c.itl_budget < c.step_overhead + worst) {
        throw std::invalid_argument("time budget must fit at least one token of either kind");
    }
}

// Compare relative slack instead of forming arrival + SLO, which can overflow.
auto prefill_rank(const RequestState& r, std::size_t index, Time now, const SchedulerConfig& c) {
    const auto slack = r.request().ttft_slo - (now - r.request().arrival);
    const bool aged = now - r.ready_since() >= c.max_prefill_wait;
    const bool urgent = slack <= c.ttft_guard;
    return std::tuple{!aged, aged ? r.ready_since() : Time::zero(),
                      !urgent, urgent ? slack : Time::zero(),
                      r.prompt_remaining(), r.request().arrival, index};
}

Tokens fit(Tokens available, Time remaining, Time per_token) {
    if (remaining <= Time::zero()) {
        return 0;
    }
    return static_cast<Tokens>(std::min<Time::rep>(available, remaining / per_token));
}

std::size_t take_next(std::span<std::size_t>& heap, const auto& later) {
    std::pop_heap(heap.begin(), heap.end(), later);
    const auto next = heap.back();
    heap = heap.first(heap.size() - 1);
    return next;
}

} // namespace

RequestState::RequestState(Request request)
    : request_(request), prompt_remaining_(request.prompt_tokens),
      decode_remaining_(request.decode_tokens), ready_since_(request.arrival) {
    if (request.arrival < Time::zero() || request.decode_tokens == 0 ||
        request.ttft_slo <= Time::zero() || request.itl_slo <= Time::zero()) {
        throw std::invalid_argument("invalid request arrival, decode target or SLO");
    }
}

State RequestState::state() const noexcept {
    if (prompt_remaining_ != 0) {
        return prompt_remaining_ == request_.prompt_tokens ? State::QueuedPrefill
                                                            : State::ChunkingPrefill;
    }
    return decode_remaining_ != 0 ? State::ActiveDecode : State::Completed;
}

bool RequestState::met_slos() const noexcept {
    return state() == State::Completed && ttft_ <= request_.ttft_slo && max_itl_ <= request_.itl_slo;
}

void RequestState::advance(Work work, Tokens tokens, Time end) {
    if (end <= ready_since_) {
        throw std::invalid_argument("completion must follow arrival or previous service");
    }
    if (work == Work::Prefill && tokens > 0 && tokens <= prompt_remaining_) {
        prompt_remaining_ -= tokens;
    } else if (work == Work::Decode && tokens == 1 && state() == State::ActiveDecode) {
        if (decode_remaining_ == request_.decode_tokens) {
            ttft_ = end - request_.arrival;
        } else {
            max_itl_ = std::max(max_itl_, end - ready_since_);
        }
        --decode_remaining_;
    } else {
        throw std::invalid_argument("operation does not match request progress");
    }
    ready_since_ = end;
}

DualSloScheduler::DualSloScheduler(std::size_t max_requests, SchedulerConfig config, Policy policy)
    : config_(config), policy_(policy), candidates_(max_requests),
      selected_(std::min<std::size_t>(max_requests, config.token_budget)) {
    validate(config_, policy_);
}

StepPlan DualSloScheduler::plan_next_step(Time now, std::span<const RequestState> requests) {
    if (now < Time::zero() || requests.size() > candidates_.size()) {
        throw std::invalid_argument("invalid planning time or insufficient scheduler capacity");
    }

    const auto& c = config_;
    const bool adaptive = policy_ == Policy::AdaptiveDualSlo;
    Time prefill_limit = c.itl_budget;
    // Grow two disjoint queues from opposite ends of the index array.
    std::size_t decode_end = 0;
    auto prefill_begin = candidates_.size();
    for (std::size_t i = 0; i < requests.size(); ++i) {
        const auto& r = requests[i];
        if (r.ready_since() > now || r.state() == State::Completed) {
            continue;
        }
        if (r.state() != State::ActiveDecode) {
            candidates_[--prefill_begin] = i;
            continue;
        }
        candidates_[decode_end++] = i;
        if (adaptive && r.decode_remaining() < r.request().decode_tokens) {
            // A skipped decoder has already spent part of its ITL allowance.
            const auto slack = r.request().itl_slo - (now - r.ready_since());
            prefill_limit = std::min(prefill_limit, std::max(slack, Time::zero()));
        }
    }
    if (decode_end == 0 && prefill_begin == candidates_.size()) {
        return {};
    }

    StepPlan plan;
    plan.duration = c.step_overhead;
    std::size_t count = 0;
    const auto decode = [&] {
        auto slots = c.token_budget - plan.prefill_tokens;
        if (adaptive) {
            slots = fit(slots, c.itl_budget - plan.duration, c.per_decode);
        }
        if (slots == 0 || decode_end == 0) {
            return;
        }
        auto heap = std::span{candidates_}.first(decode_end);
        const auto later = [&](std::size_t a, std::size_t b) {
            return std::tuple{requests[a].ready_since(), a} >
                   std::tuple{requests[b].ready_since(), b};
        };
        std::make_heap(heap.begin(), heap.end(), later);
        while (!heap.empty() && plan.decode_tokens < slots) {
            selected_[count++] = {take_next(heap, later), Work::Decode, 1};
            ++plan.decode_tokens;
        }
        plan.duration += c.per_decode * plan.decode_tokens;
    };
    const auto prefill = [&] {
        auto slots = c.token_budget - plan.decode_tokens;
        if (adaptive) {
            slots = fit(slots, prefill_limit - plan.duration, c.per_prefill);
        }
        if (slots == 0 || prefill_begin == candidates_.size()) {
            return;
        }
        auto heap = std::span{candidates_}.subspan(prefill_begin);
        const auto later = [&](std::size_t a, std::size_t b) {
            if (adaptive) {
                return prefill_rank(requests[a], a, now, c) > prefill_rank(requests[b], b, now, c);
            }
            return std::tuple{requests[a].request().arrival, a} >
                   std::tuple{requests[b].request().arrival, b};
        };
        std::make_heap(heap.begin(), heap.end(), later);
        while (!heap.empty() && slots > 0) {
            const auto index = take_next(heap, later);
            auto chunk = std::min(slots, requests[index].prompt_remaining());
            if (policy_ == Policy::DecodeFirstFixedChunk) {
                chunk = std::min(chunk, c.fixed_chunk);
            }
            selected_[count++] = {index, Work::Prefill, chunk};
            plan.prefill_tokens += chunk;
            slots -= chunk;
        }
        plan.duration += c.per_prefill * plan.prefill_tokens;
    };

    if (policy_ == Policy::PrefillFirst) {
        prefill();
        decode();
    } else {
        decode();
        prefill();
    }
    plan.allocations = std::span{selected_}.first(count);
    return plan;
}

} // namespace preempt_sched
