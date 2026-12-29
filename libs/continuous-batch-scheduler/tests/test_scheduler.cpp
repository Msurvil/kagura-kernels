// SPDX-License-Identifier: MIT
#include <continuous_batch_scheduler/scheduler.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using namespace cbs;
using enum PreemptionMode;

#define CHECK(condition) do { if (!(condition)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed " #condition); } while (false)

template<class Exception, class F>
void check_throws(F f) {
    try { f(); } catch (const Exception&) { return; }
    throw std::runtime_error("missing expected exception");
}

void submit(Scheduler& s, Request r) {
    CHECK(s.submit(r) == Admission::accepted);
}

const StepBatch& plan(Scheduler& s) {
    CHECK(s.verify_invariants());
    const auto& b = s.plan_step();
    CHECK(b.tick == s.now());
    CHECK(s.verify_invariants());
    return b;
}

const StepResult& complete(Scheduler& s) {
    const auto& r = s.complete_step();
    CHECK(s.verify_invariants());
    return r;
}

void drain(Scheduler& s, std::size_t limit = 100) {
    while (s.size()) {
        CHECK(limit-- > 0);
        plan(s);
        complete(s);
    }
}

void lifecycle() {
    Scheduler s({4, 4, 5, 2});
    check_throws<std::logic_error>([&] { s.complete_step(); });
    submit(s, {10, 0, 4, 3, 0, 2});
    for (int i = 0; i < 2; ++i) {
        const auto& idle = plan(s);
        CHECK(idle.prefill_chunks.empty() && idle.decode_entries.empty());
        complete(s);
    }
    const auto& b = plan(s);
    CHECK(b.prefill_chunks.size() == 1 && b.prefill_chunks[0].token_count == 4);
    CHECK(s.progress(10)->prefilled_tokens == 0);
    CHECK(s.free_kv_blocks() == 3 && s.active_seqs() == 1);
    check_throws<std::logic_error>([&] { (void)s.plan_step(); });
    check_throws<std::logic_error>([&] { (void)s.submit({11, 0, 1, 1}); });
    complete(s);
    for (unsigned i = 0; i < 3; ++i) {
        const auto& batch = plan(s);
        CHECK(batch.decode_entries.size() == 1 && batch.prefill_chunks.empty());
        CHECK(batch.decode_entries[0].req_id == 10 && batch.decode_entries[0].output_index == i);
        CHECK(batch.decode_entries[0].new_blocks == (i == 0 ? 1u : 0u));
        CHECK(s.free_kv_blocks() == 2);
        const auto& result = complete(s);
        if (i < 2) {
            CHECK(result.completed.empty() && result.freed_blocks == 0);
            CHECK(s.progress(10)->generated_tokens == i + 1);
        } else {
            CHECK(result.completed.size() == 1 && result.freed_blocks == 2);
            const auto& done = result.completed.front();
            CHECK(done.req_id == 10 && done.finish_tick == 6 && done.ttft_ticks() == 2);
            CHECK(done.output_tokens == 3 && done.mean_itl_ticks() == 1);
        }
    }
    CHECK(!s.progress(10) && s.free_kv_blocks() == 4 && !s.size());
}

void chunking() {
    Scheduler s({8, 3, 4, 2});
    submit(s, {1, 0, 11, 2});
    submit(s, {2, 0, 1, 1});
    for (unsigned i = 0; i < 3; ++i) {
        const auto& b = plan(s);
        CHECK(b.prefill_chunks.size() == (i == 2 ? 2u : 1u));
        const auto& c = b.prefill_chunks.front();
        CHECK(c.req_id == 1 && c.start_token == 4 * i);
        CHECK(c.token_count == (i == 2 ? 3u : 4u));
        if (i == 2) CHECK(b.prefill_chunks.back().req_id == 2);
        complete(s);
    }
    submit(s, {3, 99, 5, 1, 0, s.now()});
    CHECK(plan(s).decode_entries.size() == 2);
    complete(s);
    const auto& b = plan(s);
    CHECK(b.decode_entries.size() == 1 && b.prefill_chunks.size() == 1);
    CHECK(b.prefill_chunks.front().token_count == 3);
    complete(s);
    drain(s);
    CHECK(s.telemetry().prefill_tokens == 17 && s.telemetry().decode_tokens == 4);
}

void eviction(PreemptionMode mode) {
    const bool swap = mode == PREEMPT_SWAP;
    Scheduler s({3, 4, 8, 2, mode});
    submit(s, {1, 5, 3, 6});
    submit(s, {2, 0, 3, 3});
    for (int i = 0; i < 6; ++i) {
        CHECK(plan(s).preempted_ids.empty());
        complete(s);
    }
    CHECK(s.progress(2)->generated_tokens == 1);
    const auto& b = plan(s);
    CHECK(b.preempted_ids == std::vector<RequestId>{2});
    CHECK(b.freed_blocks == 1 && s.free_kv_blocks() == 0);
    CHECK(b.decode_entries.size() == 1 && b.decode_entries.front().req_id == 1);
    CHECK(b.swap_outs.size() == (swap ? 1u : 0u));
    if (swap) CHECK(b.swap_outs[0].blocks == 1 && b.swap_outs[0].req_id == 2);
    CHECK(s.progress(2)->swapped == swap && s.progress(2)->kv_blocks == 0);
    CHECK(complete(s).freed_blocks == 3);
    CHECK(s.free_kv_blocks() == 3);
    if (!swap) {
        const auto& replay = plan(s);
        CHECK(replay.prefill_chunks.size() == 1);
        const auto& c = replay.prefill_chunks[0];
        CHECK(c.start_token == 0 && c.token_count == 4 && c.replay_tokens == 4);
        complete(s);
        CHECK(s.progress(2)->prefilled_tokens == 3 && s.progress(2)->generated_tokens == 1);
    }
    const auto& resumed = plan(s);
    CHECK(resumed.swap_ins.size() == (swap ? 1u : 0u));
    if (swap) CHECK(resumed.swap_ins[0].blocks == 1 && resumed.swap_ins[0].req_id == 2);
    CHECK(resumed.decode_entries.size() == 1 && resumed.decode_entries[0].output_index == 1);
    CHECK(resumed.decode_entries[0].new_blocks == (swap ? 2u : 1u));
    complete(s);
    plan(s);
    const auto& done = complete(s).completed.at(0);
    CHECK(done.preemptions == 1 && done.output_tokens == 3);
    CHECK(done.replayed_tokens == (swap ? 0u : 4u));
    CHECK(done.max_itl_ticks == (swap ? 6u : 7u));
    CHECK(s.telemetry().decode_tokens == 9 && s.telemetry().preemptions == 1);
    CHECK(s.free_kv_blocks() == 3 && !s.size());
}

void priority() {
    Scheduler s({4, 2, 8, 4});
    submit(s, {50, -1, 2, 1});
    submit(s, {1, -1, 2, 1});
    submit(s, {10, 3, 2, 1});
    submit(s, {11, 4, 2, 1});
    const auto& b = plan(s);
    CHECK(b.prefill_chunks.size() == 4);
    CHECK(b.prefill_chunks[0].req_id == 11 && b.prefill_chunks[1].req_id == 10);
    CHECK(b.prefill_chunks[2].req_id == 50 && b.prefill_chunks[3].req_id == 1);
    complete(s);
    const auto& next = plan(s);
    CHECK((next.preempted_ids == std::vector<RequestId>{1, 50}));
    CHECK(next.decode_entries.size() == 2 && next.decode_entries[0].req_id == 11);
    complete(s);
    drain(s);

    Scheduler arriving({10, 2, 2, 1});
    submit(arriving, {7, 1, 4, 1});
    submit(arriving, {8, 2, 2, 1, 0, 1});
    plan(arriving);
    complete(arriving);
    CHECK(plan(arriving).preempted_ids == std::vector<RequestId>{7});
    complete(arriving);
    drain(arriving);
    CHECK(arriving.telemetry().replayed_tokens == 2);
}

void prefix() {
    Scheduler s({4, 4, 3, 1});
    submit(s, {1, 2, 9, 1, 5});
    submit(s, {2, 1, 8, 1, 8});
    CHECK(s.free_kv_blocks() == 4);
    const auto& c = plan(s).prefill_chunks.at(0);
    CHECK(c.start_token == 5 && c.token_count == 3 && c.new_blocks == 2);
    complete(s);
    CHECK(plan(s).prefill_chunks.at(0).new_blocks == 1);
    complete(s);
    CHECK(plan(s).decode_entries.at(0).new_blocks == 0);
    complete(s);
    const auto& b = plan(s);
    CHECK(b.prefill_chunks.empty() && b.decode_entries.at(0).new_blocks == 3);
    complete(s);
    CHECK(s.telemetry().prefill_tokens == 4 && s.free_kv_blocks() == 4);

    // A slot eviction leaves a cached prefix and three computed tokens. The next
    // slice can replay those three and also advance the prompt by one.
    Scheduler resume({8, 4, 4, 2});
    submit(resume, {1, 0, 1, 1});
    submit(resume, {2, -1, 10, 1, 1});
    submit(resume, {3, 3, 1, 1, 1, 1});
    plan(resume);
    complete(resume);
    CHECK(plan(resume).preempted_ids == std::vector<RequestId>{2});
    complete(resume);
    const auto& rebuilt = plan(resume).prefill_chunks.at(0);
    CHECK(rebuilt.req_id == 2 && rebuilt.start_token == 1);
    CHECK(rebuilt.replay_tokens == 3 && rebuilt.token_count == 4);
    complete(resume);
    CHECK(resume.progress(2)->prefilled_tokens == 5);
    drain(resume);
    CHECK(resume.telemetry().prefill_tokens == 13 && resume.telemetry().replayed_tokens == 3);
}

void admission() {
    for (Config config : {Config{0, 2, 1, 1}, Config{2, 0, 1, 1},
                          Config{2, 2, 0, 1}, Config{2, 2, 1, 0}})
        check_throws<std::invalid_argument>([&] { Scheduler invalid(config); });
    Scheduler s({2, 4, 4, 1});
    CHECK(s.submit({1, 0, 9, 1}) == Admission::exceeds_kv_capacity);
    CHECK(s.submit({1, 0, 8, 1, 8}) == Admission::exceeds_kv_capacity);
    CHECK(s.submit({1, 0, 7, 2}) == Admission::exceeds_kv_capacity);
    CHECK(s.submit({1, 0, 1, 1, 2}) == Admission::invalid_request);
    CHECK(s.submit({1, 0, 1, 0}) == Admission::invalid_request);
    CHECK(!s.size() && s.verify_invariants());
    submit(s, {1, 0, 7, 1});
    CHECK(s.submit({1, 0, 1, 1}) == Admission::duplicate_id);
    drain(s);
    submit(s, {1, 0, 0, 1, 0, s.now()});
    drain(s);
    constexpr auto big = std::numeric_limits<std::uint32_t>::max();
    Scheduler wide({2, big, big, 1});
    submit(wide, {0, 0, big, 1});
    drain(wide);
    CHECK(wide.telemetry().prefill_tokens == big && wide.free_kv_blocks() == 2);
}

void telemetry() {
    Scheduler s({1, 2, 1, 1});
    CHECK(s.telemetry().fairness() == 0 && s.telemetry().mean_itl_ticks() == 0);
    submit(s, {1, 0, 0, 2});
    submit(s, {2, 0, 0, 2});
    drain(s);
    const auto& t = s.telemetry();
    CHECK(t.steps == 4 && t.completed_requests == 2 && t.output_tokens_per_tick() == 1);
    CHECK(t.ttft_samples == 2 && t.mean_ttft_ticks() == 2 && t.max_ttft_ticks == 3);
    CHECK(t.itl_samples == 2 && t.mean_itl_ticks() == 1 && t.max_itl_ticks == 1);
    CHECK(std::abs(t.fairness() - 0.9) < 1e-12);
}

void progress() {
    for (auto mode : {PREEMPT_RECOMPUTE, PREEMPT_SWAP}) {
        Scheduler one({1, 16, 1, 1, mode});
        submit(one, {1, 1, 13, 3});
        drain(one, 16);
        CHECK(one.now() == 16 && one.free_kv_blocks() == 1);

        Scheduler s({4, 2, 4, 4, mode});
        for (unsigned id = 0; id < 4; ++id) submit(s, {id, 1, 1, 7});
        plan(s);
        complete(s);
        // All four can decode in their partially occupied last page.
        CHECK(plan(s).decode_entries.size() == 4);
        complete(s);
        drain(s, 64);
        CHECK(s.free_kv_blocks() == 4 && s.telemetry().completed_requests == 4);
        CHECK(s.telemetry().preemptions >= 3 && s.telemetry().decode_tokens == 28);

        // A fully cached arrival needs three pages. The protected decode holds one.
        // Evicting the partial prefill alone would still leave it short.
        Scheduler blocked({3, 4, 4, 2, mode});
        submit(blocked, {1, 0, 1, 6});
        submit(blocked, {2, -1, 9, 2, 1});
        submit(blocked, {3, 10, 11, 1, 11, 1});
        plan(blocked);
        complete(blocked);
        const auto& b = plan(blocked);
        CHECK(b.preempted_ids.empty() && b.decode_entries.at(0).req_id == 1);
        CHECK(b.prefill_chunks.at(0).req_id == 2 && b.prefill_chunks[0].token_count == 3);
        complete(blocked);
        drain(blocked);
        CHECK(blocked.free_kv_blocks() == 3 && blocked.telemetry().completed_requests == 3);
    }
}

// The simulator maintains its own physical block ledger and logical token cursors.
// It sees only public events, and checks both sides of the plan/complete boundary.
struct Model {
    Request r;
    std::uint64_t cursor;
    std::uint64_t history;
    std::uint32_t blocks = 0;
    std::uint32_t swapped = 0;
    Tick seen = 0;
    Tick first = 0;
    Tick last = 0;
    bool finished = false;
};

void simulate(PreemptionMode mode) {
    constexpr Tick ticks = 20'000;
    constexpr Config limits{16, 8, 12, 6};
    auto config = limits;
    config.preemption = mode;
    Scheduler s(config);
    std::mt19937 rng(20261228);
    auto draw = [&](unsigned n) { return static_cast<std::uint32_t>(rng() % n); };
    std::vector<Model> model;
    std::vector<RequestId> outstanding;
    std::uint32_t free = config.total_kv_blocks;
    std::uint64_t output = 0;
    std::uint64_t itl = 0;
    std::uint64_t ttft = 0;
    std::uint64_t swaps = 0;
    std::uint64_t restores = 0;
    auto pages = [&](std::uint64_t tokens) {
        return static_cast<std::uint32_t>((tokens + config.block_size - 1) / config.block_size);
    };
    for (Tick tick = 0; tick < ticks || !outstanding.empty(); ++tick) {
        CHECK(tick < ticks + 2000);
        if (tick < ticks && outstanding.size() < 14 && draw(100) < 36) {
            const auto prompt = draw(65);
            const auto prefix = draw(3) ? draw(prompt + 1) : 0;
            Request r{model.size(), static_cast<int>(draw(7)) - 3, prompt, 1 + draw(22),
                      prefix, tick + draw(4)};
            submit(s, r);
            outstanding.push_back(r.req_id);
            model.push_back({r, prefix, prefix});
            output += r.max_new_tokens;
        }
        const Tick end = tick + 1;
        const auto& b = s.plan_step();
        CHECK(b.tick == tick && s.verify_invariants());
        std::uint32_t freed = 0;
        std::uint32_t tokens = 0;
        const bool swap = mode == PREEMPT_SWAP;
        CHECK(b.swap_outs.size() == (swap ? b.preempted_ids.size() : 0));
        for (auto id : b.preempted_ids) {
            auto& m = model.at(id);
            CHECK(m.blocks && !m.finished && m.seen != end);
            m.seen = end;
            freed += m.blocks;
            if (swap) m.swapped = m.blocks;
            else m.cursor = m.r.cached_prefix_tokens;
            m.blocks = 0;
        }
        CHECK(freed == b.freed_blocks);
        free += freed;
        for (auto transfer : b.swap_outs) {
            CHECK(model.at(transfer.req_id).swapped == transfer.blocks);
            ++swaps;
        }
        for (auto transfer : b.swap_ins) {
            auto& m = model.at(transfer.req_id);
            CHECK(transfer.blocks && m.swapped == transfer.blocks);
            m.swapped = 0;
            ++restores;
        }
        auto spend = [&](Model& m, std::uint32_t count, std::uint32_t added) {
            CHECK(!m.finished && !m.swapped && m.seen != end && m.r.arrival_tick <= tick);
            CHECK(count && added <= free);
            m.seen = end;
            free -= added;
            tokens += count;
            m.blocks += added;
            m.cursor += count;
            CHECK(m.blocks == pages(m.cursor));
            m.history = std::max(m.history, m.cursor);
        };
        for (auto d : b.decode_entries) {
            auto& m = model.at(d.req_id);
            CHECK(m.history == m.cursor && m.history == m.r.prompt_tokens + d.output_index);
            CHECK(d.output_index < m.r.max_new_tokens);
            spend(m, 1, d.new_blocks);
            if (!m.first) {
                m.first = end;
                ttft += end - m.r.arrival_tick;
            } else itl += end - m.last;
            m.last = end;
        }
        for (auto c : b.prefill_chunks) {
            auto& m = model.at(c.req_id);
            CHECK(c.start_token == m.cursor);
            CHECK(c.replay_tokens == std::min<std::uint64_t>(c.token_count, m.history - m.cursor));
            CHECK(m.cursor + c.token_count <= std::max<std::uint64_t>(m.history, m.r.prompt_tokens));
            spend(m, c.token_count, c.new_blocks);
        }
        CHECK(tokens <= config.max_tokens_per_step && free == s.free_kv_blocks());
        CHECK(s.active_seqs() <= config.max_active_seqs);
        const auto& result = s.complete_step();
        freed = 0;
        for (const auto& done : result.completed) {
            auto& m = model.at(done.req_id);
            CHECK(!m.finished && m.history == m.r.prompt_tokens + m.r.max_new_tokens);
            CHECK(done.first_token_tick == m.first && done.finish_tick == m.last && m.last == end);
            CHECK(done.output_tokens == m.r.max_new_tokens && !s.progress(done.req_id));
            freed += m.blocks;
            m.finished = true;
        }
        free += freed;
        CHECK(result.freed_blocks == freed && s.free_kv_blocks() == free);
        CHECK(s.verify_invariants());
        std::erase_if(outstanding, [&](RequestId id) { return model[id].finished; });
        CHECK(outstanding.size() == s.size());
        auto total = free;
        for (auto id : outstanding) {
            const auto& m = model[id];
            const auto p = s.progress(id).value();
            CHECK(p.kv_blocks == m.blocks && p.context_tokens == m.cursor);
            CHECK(p.prefilled_tokens == std::min<std::uint64_t>(m.r.prompt_tokens, m.history));
            CHECK(p.prefilled_tokens + p.generated_tokens == m.history);
            CHECK(p.swapped == (m.swapped != 0));
            total += m.blocks;
        }
        CHECK(total == config.total_kv_blocks);
    }
    const auto& t = s.telemetry();
    CHECK(t.completed_requests == model.size() && t.decode_tokens == output);
    CHECK(t.preemptions > 0 && swaps == restores);
    CHECK(mode == PREEMPT_SWAP ? swaps > 0 && !t.replayed_tokens : t.replayed_tokens > 0);
    CHECK(t.total_ttft_ticks == static_cast<double>(ttft));
    CHECK(t.total_itl_ticks == static_cast<double>(itl));
    CHECK(t.itl_samples + t.ttft_samples == output && free == config.total_kv_blocks);
    std::cout << (mode == PREEMPT_SWAP ? "swap" : "recompute") << " steps=" << t.steps
              << " completed=" << t.completed_requests << " preemptions=" << t.preemptions
              << " replay=" << t.replayed_tokens << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        CHECK(argc == 2);
        const std::string_view name(argv[1]);
        if (name == "lifecycle") lifecycle();
        else if (name == "chunking") chunking();
        else if (name == "recompute") eviction(PREEMPT_RECOMPUTE);
        else if (name == "swap") eviction(PREEMPT_SWAP);
        else if (name == "priority") priority();
        else if (name == "prefix") prefix();
        else if (name == "admission") admission();
        else if (name == "telemetry") telemetry();
        else if (name == "progress") progress();
        else if (name == "simulator") {
            simulate(PREEMPT_RECOMPUTE);
            simulate(PREEMPT_SWAP);
        } else throw std::runtime_error("unknown test");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
