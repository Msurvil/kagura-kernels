#include "check.hpp"
#include "spec_sim/model.hpp"

int main() {
    const spec_sim::VerifyLatency verify[]{{100}, {100, 2}, {100}, {100}, {150, 7}};
    const spec_sim::DraftLatency draft[]{{55, 9}, {20, 3}};
    spec_sim::Hardware hw{{1000, 100, 100, 100, 150, 1}, verify, draft};
    const spec_sim::Acceptance alpha{0.5, 0.25, 0.0, 1.0};
    const spec_sim::Model model(hw, alpha);
    const auto ar = model.baseline();
    CHECK(ar.tokens_per_second == 10'000);
    CHECK(ar.allocation.target_slots == 9);
    CHECK(model.evaluate({}, 0)->tree == ar.tree);
    CHECK(!model.evaluate({}, 1));

    const auto early = model.evaluate({2, 1}, 1);
    CHECK(early);
    CHECK(check::near(early->expected_tokens, 1 + 0.75 + 0.75 * 0.25));
    CHECK(early->draft_us == 46);
    CHECK(early->verify_us == 171);
    CHECK(check::near(early->tokens_per_second, 1'937'500.0 / 217));

    const auto late = model.evaluate({1, 2}, 1);
    CHECK(late);
    CHECK(check::near(late->expected_tokens, 1.71875));
    CHECK(late->verify_us == 100);
    CHECK(late->draft_us == 43);
    CHECK(model.evaluate({1, 1, 1, 1}, 0)->expected_tokens == 1.625);
    CHECK(!model.evaluate({3, 1}, 0));

    hw.axis = spec_sim::VerifyAxis::width;
    const spec_sim::Model width_model(hw, alpha);
    CHECK(width_model.evaluate({2, 1}, 1)->verify_us == 106);
    CHECK(width_model.evaluate({1, 2}, 1)->verify_us == 106);
    CHECK(!width_model.evaluate({6}, 1));
    std::array<spec_sim::VerifyLatency, 64> wide{};
    wide.fill({100});
    hw.verify = wide;
    const spec_sim::Model rare(hw, {1e-17});
    const auto broad = rare.evaluate({64}, 0);
    CHECK(broad && broad->expected_tokens == 1.0 + 64e-17);
    CHECK(spec_sim::Model(hw, {1}).evaluate({64}, 0)->expected_tokens == 2.0);
}
