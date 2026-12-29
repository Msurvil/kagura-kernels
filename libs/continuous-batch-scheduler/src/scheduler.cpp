// SPDX-License-Identifier: MIT
#include <continuous_batch_scheduler/scheduler.hpp>

#include <algorithm>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace cbs {
namespace {

double mean(double sum, std::uint64_t count) {
    return count == 0 ? 0.0 : sum / static_cast<double>(count);
}

struct State {
    Request request;
    std::uint64_t order;
    Progress progress;
    std::uint32_t reserved_tokens = 0;
    bool evicted = false;
    std::uint64_t preemptions = 0;
    std::uint64_t replayed = 0;
    std::uint64_t prefill_work = 0;
    Tick first_token = 0;
    Tick last_token = 0;
    Tick max_itl = 0;

    State(Request r, std::uint64_t submission)
        : request(r), order(submission),
          progress{r.cached_prefix_tokens, 0, r.cached_prefix_tokens, 0, false} {}

    std::uint64_t history() const {
        return std::uint64_t{progress.prefilled_tokens} + progress.generated_tokens;
    }

    std::uint64_t prefill_target() const {
        return std::uint64_t{request.prompt_tokens} + progress.generated_tokens;
    }

    bool can_decode() const { return progress.context_tokens == prefill_target(); }
};

struct HigherPriority {
    using is_transparent = void;

    bool operator()(const State* a, const State* b) const {
        if (a->request.priority != b->request.priority)
            return a->request.priority > b->request.priority;
        if (a->request.arrival_tick != b->request.arrival_tick)
            return a->request.arrival_tick < b->request.arrival_tick;
        return a->order < b->order;
    }
};

} // namespace

double Completion::mean_itl_ticks() const {
    return mean(static_cast<double>(finish_tick - first_token_tick), output_tokens - 1);
}

double Telemetry::mean_ttft_ticks() const { return mean(total_ttft_ticks, ttft_samples); }
double Telemetry::mean_itl_ticks() const { return mean(total_itl_ticks, itl_samples); }
double Telemetry::output_tokens_per_tick() const {
    return mean(static_cast<double>(decode_tokens), steps);
}

double Telemetry::fairness() const {
    if (completed_requests == 0) return 0;
    return (sum_rates * sum_rates) / (static_cast<double>(completed_requests) * sum_squared_rates);
}

struct Scheduler::Impl {
    Config config;
    std::uint32_t free_blocks;
    std::uint64_t next_order = 0;
    std::uint64_t finished_outputs = 0;
    Telemetry stats;
    // Map elements have stable addresses across rehashes. Remove pointers before erasing a state.
    std::unordered_map<RequestId, State> live;
    std::multimap<Tick, State*> future;
    std::set<State*, HigherPriority> ready;
    std::set<State*, HigherPriority> running;
    std::vector<State*> victims;
    StepBatch batch{};
    StepResult result{};
    bool pending = false;
    std::uint32_t free_before_plan = 0;

    explicit Impl(Config c) : config(c), free_blocks(c.total_kv_blocks) {
        if (!c.total_kv_blocks || !c.block_size || !c.max_tokens_per_step || !c.max_active_seqs)
            throw std::invalid_argument("all scheduler limits must be positive");
    }

    // Context length was checked against the pool's 64-bit capacity at submission.
    std::uint32_t blocks_for(std::uint64_t tokens) const {
        return static_cast<std::uint32_t>((tokens + config.block_size - 1) / config.block_size);
    }

    Admission submit(Request r) {
        if (pending) throw std::logic_error("cannot submit during a planned step");
        if (r.max_new_tokens == 0 || r.cached_prefix_tokens > r.prompt_tokens)
            return Admission::invalid_request;
        const auto capacity = std::uint64_t{config.total_kv_blocks} * config.block_size;
        if (std::uint64_t{r.prompt_tokens} + r.max_new_tokens > capacity)
            return Admission::exceeds_kv_capacity;
        auto [it, inserted] = live.try_emplace(r.req_id, r, next_order);
        if (!inserted) return Admission::duplicate_id;
        ++next_order;
        if (r.arrival_tick > stats.steps)
            future.emplace(r.arrival_tick, &it->second);
        else
            ready.insert(&it->second);
        return Admission::accepted;
    }

    void evict(State& s) {
        auto& p = s.progress;
        batch.preempted_ids.push_back(s.request.req_id);
        batch.freed_blocks += p.kv_blocks;
        free_blocks += p.kv_blocks;
        running.erase(&s);
        if (config.preemption == PreemptionMode::PREEMPT_SWAP) {
            batch.swap_outs.push_back({s.request.req_id, p.kv_blocks});
            p.swapped = true;
        } else {
            p.context_tokens = s.request.cached_prefix_tokens;
        }
        p.kv_blocks = 0;
        s.evicted = true;
        ++s.preemptions;
    }

    // Select a whole victim set before mutation. Never evict to grow a slice
    // that can already make progress, or to serve a lower-ranked request.
    bool make_room(State& s) {
        const auto& p = s.progress;
        const auto minimum = blocks_for(p.context_tokens + 1) - p.kv_blocks;
        const bool need_slot = !p.kv_blocks && running.size() == config.max_active_seqs;
        if (!need_slot && minimum <= free_blocks) return true;

        victims.clear();
        auto available = free_blocks;
        for (auto it = running.rbegin(); it != running.rend(); ++it) {
            State* other = *it;
            if (!HigherPriority{}(&s, other)) break;
            if (other->reserved_tokens) continue;
            victims.push_back(other);
            available += other->progress.kv_blocks;
            if (available >= minimum) break;
        }
        if (victims.empty() || available < minimum) return false;
        for (State* victim : victims) evict(*victim);
        return true;
    }

    void schedule(State& s, std::uint32_t& budget) {
        if (!make_room(s)) return;
        auto& p = s.progress;
        const RequestId id = s.request.req_id;
        const bool decode = s.can_decode();
        const auto capacity = std::uint64_t{free_blocks + p.kv_blocks} * config.block_size;
        const auto count = decode ? 1u : static_cast<std::uint32_t>(std::min({
            std::uint64_t{budget}, capacity - p.context_tokens,
            s.prefill_target() - p.context_tokens}));
        const auto blocks = blocks_for(p.context_tokens + count);
        const auto added = blocks - p.kv_blocks;

        if (!p.kv_blocks) running.insert(&s);
        if (p.swapped) {
            batch.swap_ins.push_back({id, blocks_for(p.context_tokens)});
            p.swapped = false;
        }
        if (decode) {
            batch.decode_entries.push_back({id, p.generated_tokens, added});
        } else {
            const auto replay = std::min<std::uint64_t>(count, s.history() - p.context_tokens);
            batch.prefill_chunks.push_back({id, p.context_tokens, count,
                                            static_cast<std::uint32_t>(replay), added});
        }
        budget -= count;
        free_blocks -= added;
        p.kv_blocks = blocks;
        s.reserved_tokens = count;
    }

    const StepBatch& plan() {
        if (pending) throw std::logic_error("previous step is still pending");
        if (stats.steps == std::numeric_limits<Tick>::max())
            throw std::overflow_error("scheduler tick exhausted");
        batch.tick = stats.steps;
        batch.decode_entries.clear();
        batch.prefill_chunks.clear();
        batch.preempted_ids.clear();
        batch.swap_ins.clear();
        batch.swap_outs.clear();
        batch.freed_blocks = 0;
        free_before_plan = free_blocks;
        auto budget = config.max_tokens_per_step;

        // Only lower-ranked residents can be erased, so the current iterator stays valid.
        for (State* s : running) {
            if (!budget) break;
            if (s->can_decode()) schedule(*s, budget);
        }
        // Include waiting, suspended and partially prefilled requests in rank order.
        // If no decode ran, the highest rank can always claim enough pages for one token.
        for (State* s : ready) {
            if (!budget) break;
            const auto planned = batch.decode_entries.size() + batch.prefill_chunks.size();
            if (planned == running.size() &&
                (!free_blocks || planned == config.max_active_seqs)) break;
            if (!s->reserved_tokens && !s->evicted) schedule(*s, budget);
        }
        pending = true;
        return batch;
    }

    void record_decode(State& s, Tick end) {
        if (s.progress.generated_tokens == 0) {
            s.first_token = end;
            const Tick ttft = end - s.request.arrival_tick;
            ++stats.ttft_samples;
            stats.total_ttft_ticks += static_cast<double>(ttft);
            stats.max_ttft_ticks = std::max(stats.max_ttft_ticks, ttft);
        } else {
            const Tick itl = end - s.last_token;
            s.max_itl = std::max(s.max_itl, itl);
            ++stats.itl_samples;
            stats.total_itl_ticks += static_cast<double>(itl);
            stats.max_itl_ticks = std::max(stats.max_itl_ticks, itl);
        }
        s.last_token = end;
        ++stats.decode_tokens;
        ++s.progress.generated_tokens;
        ++s.progress.context_tokens;
        s.reserved_tokens = 0;
    }

    void finish(State& s, Tick end) {
        const auto r = s.request;
        result.completed.push_back({r.req_id, r.arrival_tick, s.first_token, end, s.max_itl,
                                    s.progress.generated_tokens, s.preemptions, s.replayed});
        const double rate = static_cast<double>(s.progress.generated_tokens) /
                            static_cast<double>(end - r.arrival_tick);
        stats.sum_rates += rate;
        stats.sum_squared_rates += rate * rate;
        ++stats.completed_requests;
        finished_outputs += s.progress.generated_tokens;
        result.freed_blocks += s.progress.kv_blocks;
        free_blocks += s.progress.kv_blocks;
        running.erase(&s);
        ready.erase(&s);
        live.erase(r.req_id);
    }

    const StepResult& complete() {
        if (!pending) throw std::logic_error("no planned step");
        const Tick end = stats.steps + 1;
        result.freed_blocks = 0;
        result.completed.clear();
        for (RequestId id : batch.preempted_ids) live.at(id).evicted = false;
        stats.preemptions += batch.preempted_ids.size();
        for (const auto& chunk : batch.prefill_chunks) {
            State& s = live.at(chunk.req_id);
            s.progress.context_tokens += chunk.token_count;
            s.progress.prefilled_tokens += chunk.token_count - chunk.replay_tokens;
            s.prefill_work += chunk.token_count;
            s.replayed += chunk.replay_tokens;
            s.reserved_tokens = 0;
            stats.prefill_tokens += chunk.token_count;
            stats.replayed_tokens += chunk.replay_tokens;
        }
        for (const auto& entry : batch.decode_entries) {
            State& s = live.at(entry.req_id);
            record_decode(s, end);
            if (s.progress.generated_tokens == s.request.max_new_tokens) finish(s, end);
        }
        stats.steps = end;
        while (!future.empty() && future.begin()->first <= end) {
            ready.insert(future.begin()->second);
            future.erase(future.begin());
        }
        pending = false;
        return result;
    }

    bool verify_batch(std::size_t reserved, std::size_t evicted) const {
        if (!pending) return !reserved && !evicted;
        if (batch.tick != stats.steps || evicted != batch.preempted_ids.size() ||
            reserved != batch.decode_entries.size() + batch.prefill_chunks.size() ||
            (!ready.empty() && !reserved)) return false;
        std::unordered_set<RequestId> seen;
        std::uint64_t tokens = 0;
        std::uint64_t allocated = 0;
        for (const auto& e : batch.decode_entries) {
            const auto& s = live.at(e.req_id);
            if (!seen.insert(e.req_id).second || !s.can_decode() || s.reserved_tokens != 1 ||
                e.output_index != s.progress.generated_tokens) return false;
            ++tokens;
            allocated += e.new_blocks;
        }
        for (const auto& c : batch.prefill_chunks) {
            const auto& s = live.at(c.req_id);
            if (!seen.insert(c.req_id).second || s.can_decode() || !c.token_count ||
                s.reserved_tokens != c.token_count || c.start_token != s.progress.context_tokens ||
                c.start_token + c.token_count > s.prefill_target() ||
                c.replay_tokens != std::min<std::uint64_t>(c.token_count, s.history() - c.start_token))
                return false;
            tokens += c.token_count;
            allocated += c.new_blocks;
        }
        for (auto id : batch.preempted_ids)
            if (!seen.insert(id).second || !live.at(id).evicted) return false;
        if (config.preemption == PreemptionMode::PREEMPT_SWAP) {
            if (batch.swap_outs.size() != evicted) return false;
            std::uint64_t released = 0;
            for (std::size_t i = 0; i < evicted; ++i) {
                const auto& transfer = batch.swap_outs[i];
                if (transfer.req_id != batch.preempted_ids[i] ||
                    transfer.blocks != blocks_for(live.at(transfer.req_id).progress.context_tokens))
                    return false;
                released += transfer.blocks;
            }
            if (released != batch.freed_blocks) return false;
            for (const auto& transfer : batch.swap_ins) {
                const auto& s = live.at(transfer.req_id);
                if (!s.reserved_tokens || !seen.erase(transfer.req_id) ||
                    transfer.blocks != blocks_for(s.progress.context_tokens)) return false;
            }
        } else if (!batch.swap_outs.empty() || !batch.swap_ins.empty()) return false;
        return tokens <= config.max_tokens_per_step &&
               free_before_plan + std::uint64_t{batch.freed_blocks} == free_blocks + allocated;
    }

    bool verify() const {
        if (running.size() > config.max_active_seqs || ready.size() + future.size() != live.size() ||
            next_order != stats.completed_requests + live.size() ||
            stats.ttft_samples + stats.itl_samples != stats.decode_tokens)
            return false;
        std::uint64_t blocks = free_blocks;
        std::uint64_t outputs = finished_outputs;
        std::uint64_t first_tokens = stats.completed_requests;
        std::size_t reserved = 0;
        std::size_t evicted = 0;
        for (const auto& [id, s] : live) {
            const auto& p = s.progress;
            const auto& r = s.request;
            if (r.req_id != id || ready.contains(&s) != (r.arrival_tick <= stats.steps) ||
                running.contains(&s) != (p.kv_blocks > 0)) return false;
            if (p.kv_blocks) {
                if (r.arrival_tick > stats.steps || p.swapped || s.evicted ||
                    p.kv_blocks != blocks_for(p.context_tokens + s.reserved_tokens)) return false;
            } else if (s.reserved_tokens || (!p.swapped && p.context_tokens != r.cached_prefix_tokens)) {
                return false;
            }
            // Replay may rewind the KV cursor, but never retracts useful work or output.
            if (p.prefilled_tokens < r.cached_prefix_tokens || p.prefilled_tokens > r.prompt_tokens ||
                p.generated_tokens >= r.max_new_tokens ||
                p.context_tokens < r.cached_prefix_tokens || p.context_tokens > s.history() ||
                (config.preemption == PreemptionMode::PREEMPT_SWAP && p.context_tokens != s.history()) ||
                s.prefill_work + r.cached_prefix_tokens != s.replayed + p.prefilled_tokens ||
                (p.generated_tokens && (p.prefilled_tokens != r.prompt_tokens ||
                    s.first_token <= r.arrival_tick || s.first_token > s.last_token ||
                    s.last_token - s.first_token < p.generated_tokens - 1 ||
                    s.last_token > stats.steps))) return false;
            blocks += p.kv_blocks;
            outputs += p.generated_tokens;
            first_tokens += p.generated_tokens != 0;
            reserved += s.reserved_tokens != 0;
            evicted += s.evicted;
        }
        return blocks == config.total_kv_blocks && outputs == stats.decode_tokens &&
               first_tokens == stats.ttft_samples && verify_batch(reserved, evicted);
    }
};

Scheduler::Scheduler(Config config) : impl_(std::make_unique<Impl>(config)) {}
Scheduler::~Scheduler() = default;
Admission Scheduler::submit(Request r) { return impl_->submit(r); }
const StepBatch& Scheduler::plan_step() { return impl_->plan(); }
const StepResult& Scheduler::complete_step() { return impl_->complete(); }
Tick Scheduler::now() const { return impl_->stats.steps; }
std::size_t Scheduler::size() const { return impl_->live.size(); }
std::size_t Scheduler::active_seqs() const { return impl_->running.size(); }
std::uint32_t Scheduler::free_kv_blocks() const { return impl_->free_blocks; }
std::optional<Progress> Scheduler::progress(RequestId id) const {
    const auto it = impl_->live.find(id);
    if (it == impl_->live.end()) return std::nullopt;
    return it->second.progress;
}
const Telemetry& Scheduler::telemetry() const { return impl_->stats; }
bool Scheduler::verify_invariants() const { return impl_->verify(); }

} // namespace cbs
