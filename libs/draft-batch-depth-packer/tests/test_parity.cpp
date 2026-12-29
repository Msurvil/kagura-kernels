#include "check.hpp"

#include <algorithm>

namespace {

struct Marginal {
    std::uint32_t score;
    std::size_t level;
    std::size_t request;
};

// Full ordering of all draft positions, independent of the budgeter's
// incremental selection. A shallower level wins ties before input order.
draft_batch::DepthPlan reference_plan(std::span<const draft_batch::Request> requests,
                                      std::size_t budget) {
    using namespace draft_batch;
    std::array<Marginal, max_requests * max_depth> all{};
    std::size_t n = 0;
    for (std::size_t i = 0; i < requests.size(); ++i) {
        const auto& r = requests[i];
        if (!r.is_speculative) {
            continue;
        }
        for (std::size_t j = 0; j < r.draft_tokens.size(); ++j) {
            const auto chance = r.prefix_bps.empty() ? certainty_bps : r.prefix_bps[j];
            all[n++] = {std::uint32_t{r.priority} * chance, j, i};
        }
    }
    auto active = std::span{all}.first(n);
    std::ranges::sort(active, [](const Marginal& a, const Marginal& b) {
        if (a.score != b.score) {
            return a.score > b.score;
        }
        if (a.level != b.level) {
            return a.level < b.level;
        }
        return a.request < b.request;
    });
    DepthPlan result{};
    result.total_slots = (std::min)(budget, requests.size() + n);
    for (const auto& m : active.first(result.total_slots - requests.size())) {
        CHECK(result.depths[m.request] == m.level);
        ++result.depths[m.request];
    }
    return result;
}

} // namespace

int main() {
    using namespace draft_batch;
    std::array<std::array<Token, max_depth>, max_requests> drafts{};
    std::array<std::array<std::uint16_t, max_depth>, max_requests> probabilities{};
    std::array<Request, max_requests> inputs{};
    std::array<std::uint8_t, max_slots> flags{};
    std::array<Verdict, max_requests> out{};
    std::array<Verdict, max_requests> repeat{};
    test::Random random{0xadd106U};
    VerificationBatch batch;
    for (std::size_t trial = 0; trial < 2048; ++trial) {
        const std::size_t count = trial % max_requests + 1;
        const std::size_t budget = count + random.next() % (count * 6);
        auto requests = std::span{inputs}.first(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto k = random.next() % (max_depth + 1);
            auto tokens = std::span{drafts[i]}.first(k);
            auto chances = std::span{probabilities[i]}.first(k);
            std::uint16_t prior = certainty_bps;
            for (std::size_t j = 0; j < k; ++j) {
                tokens[j] = static_cast<Token>(i * 10 + j + 1);
                prior = static_cast<std::uint16_t>(random.next() % (prior + 1U));
                chances[j] = prior;
            }
            requests[i] = Request{static_cast<SequenceId>(1000 - i), random.next() % 50000,
                                  tokens, random.next() % 5 != 0, static_cast<Token>(i * 10)};
            if (trial % 3 != 0 && random.next() % 2 == 0) {
                requests[i].prefix_bps = chances;
                requests[i].priority = static_cast<std::uint16_t>(random.next() % 6);
            }
        }
        const auto plan = ::reference_plan(requests, budget);
        CHECK(batch.pack(requests, budget) == Status::ok);
        CHECK(batch.size() == plan.total_slots);
        auto accepted = std::span{flags}.first(batch.size());
        for (auto& flag : accepted) {
            flag = static_cast<std::uint8_t>(random.next() % 3);
        }
        CHECK(batch.unpack_verdicts(accepted, out) == Status::ok);
        const auto view = batch.live();
        CHECK(view.req_offsets.front() == 0);
        std::size_t offset = 0;
        std::size_t accounted = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const auto& r = requests[i];
            Verdict expected{};
            expected.seq_id = r.seq_id;
            bool keep = true;
            for (std::size_t j = 0; j <= plan.depths[i]; ++j) {
                const Token token = j == 0 ? r.input_token : r.draft_tokens[j - 1];
                CHECK(view.flat_tokens[offset] == token);
                CHECK(view.flat_pos[offset] == r.base_pos + j);
                CHECK(view.slot_to_req[offset] == i);
                CHECK(view.kv_write_slots[offset] == (KvSlot{r.seq_id} << 32) + r.base_pos + j);
                keep = keep && (j == 0 || accepted[offset] != 0);
                if (keep) {
                    expected.committed_tokens[expected.committed_count++] = token;
                } else {
                    ++expected.kv_rollback_len;
                }
                ++offset;
            }
            expected.next_pos = r.base_pos + expected.committed_count;
            CHECK(test::same_verdict(out[i], expected));
            CHECK(view.req_offsets[i + 1] == offset);
            accounted += out[i].committed_count;
            accounted += out[i].kv_rollback_len;
        }
        CHECK(accounted == batch.size() && offset == batch.size());
        CHECK(batch.pack(requests, budget) == Status::ok);
        CHECK(batch.unpack_verdicts(accepted, repeat) == Status::ok);
        for (std::size_t i = 0; i < count; ++i) {
            CHECK(test::same_verdict(out[i], repeat[i]));
        }
        const auto change = random.next() % count;
        const auto offsets = batch.live().req_offsets;
        for (std::size_t j = offsets[change]; j < offsets[change + 1]; ++j) {
            accepted[j] = static_cast<std::uint8_t>(accepted[j] == 0);
        }
        CHECK(batch.unpack_verdicts(accepted, repeat) == Status::ok);
        for (std::size_t i = 0; i < count; ++i) {
            if (i != change) {
                CHECK(test::same_verdict(out[i], repeat[i]));
            }
        }
    }
}
