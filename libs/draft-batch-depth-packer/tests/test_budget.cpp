#include "check.hpp"

int main() {
    using namespace draft_batch;
    constexpr std::array<Token, 4> tokens{1, 2, 3, 4};
    const auto drafts = std::span{tokens};
    std::array requests{
        Request{9, 0, drafts, true, 11},
        Request{1, 0, drafts.first(1), true, 22},
        Request{8, 0, drafts.first(3), true, 33},
        Request{7, 0, drafts, false, 44}
    };
    constexpr std::array<std::array<std::uint8_t, 4>, 9> expected{{
        {0, 0, 0, 0}, {1, 0, 0, 0}, {1, 1, 0, 0}, {1, 1, 1, 0},
        {2, 1, 1, 0}, {2, 1, 2, 0}, {3, 1, 2, 0}, {3, 1, 3, 0}, {4, 1, 3, 0}
    }};
    DepthPlan plan;
    VerificationBatch batch;
    for (std::size_t extra = 0; extra < expected.size(); ++extra) {
        const auto limit = requests.size() + extra;
        CHECK(BatchDepthBudgeter::plan(requests, limit, plan) == Status::ok);
        CHECK(plan.total_slots == limit);
        CHECK(batch.pack(requests, limit) == Status::ok);
        const auto slots = batch.live();
        CHECK(batch.size() == limit);
        for (std::size_t i = 0; i < requests.size(); ++i) {
            CHECK(plan.depths[i] == expected[extra][i]);
            const std::size_t start = slots.req_offsets[i];
            CHECK(slots.req_offsets[i + 1] == start + 1 + expected[extra][i]);
            CHECK(slots.flat_tokens[start] == requests[i].input_token);
            for (std::size_t j = 0; j < expected[extra][i]; ++j) {
                CHECK(slots.flat_tokens[start + 1 + j] == tokens[j]);
            }
        }
    }
    constexpr std::array<std::uint16_t, 4> p0{9000, 8000, 3000, 0};
    constexpr std::array<std::uint16_t, 1> p1{4000};
    constexpr std::array<std::uint16_t, 3> p2{8000, 8000, 5000};
    requests[0].prefix_bps = p0;
    requests[1].prefix_bps = p1;
    requests[2].prefix_bps = p2;
    CHECK(BatchDepthBudgeter::plan(requests, 6, plan) == Status::ok);
    CHECK(plan.depths[0] == 1 && plan.depths[1] == 0 && plan.depths[2] == 1);
    requests[1].priority = 3;
    CHECK(BatchDepthBudgeter::plan(requests, 6, plan) == Status::ok);
    CHECK(plan.depths[0] == 1 && plan.depths[1] == 1 && plan.depths[2] == 0);
    requests[2].priority = 65535;
    CHECK(BatchDepthBudgeter::plan(requests, 6, plan) == Status::ok);
    CHECK(plan.depths[0] == 0 && plan.depths[1] == 0 && plan.depths[2] == 2);
    CHECK(BatchDepthBudgeter::plan(requests, 3, plan) == Status::insufficient_budget);
    CHECK(plan.total_slots == 6 && plan.depths[2] == 2);
}
