#include "check.hpp"
#include "conf_depth/controller.hpp"

#include <array>

int main() {
    using conf_depth::StopReason;
    conf_depth::Controller controller;
    const std::array half{0.5, 0.25};
    const auto first = controller.step(half);
    CHECK(first && !first->stop());
    CHECK(first->depth == 1 && first->features.margin == 0.25);
    CHECK(first->survival == 0.5);
    CHECK(first->expected_committed == 1.5);
    CHECK(test::close(first->utility, 1.5 / 1.10));
    CHECK(first->next_utility && test::close(*first->next_utility, 1.75 / 1.24));

    const auto second = controller.step(half);
    CHECK(second && second->depth == 2);
    CHECK(second->survival == 0.25 && second->expected_committed == 1.75);
    CHECK(second->utility == *first->next_utility);
    CHECK(second->next_utility && test::close(*second->next_utility, 1.875 / 1.38));
    CHECK(second->reason == StopReason::marginal_loss);
    CHECK(!controller.step(half));

    controller.reset();
    const auto forecast = controller.step(half, 0.1);
    CHECK(forecast && forecast->reason == StopReason::marginal_loss);
    CHECK(forecast->alpha == 0.5);
    CHECK(forecast->next_utility && test::close(*forecast->next_utility, 1.55 / 1.24));

    // Ties continue. 1.5 / 6 == 1.75 / 7.
    conf_depth::Config config;
    config.draft_ms = 1.0;
    config.verify_ms.fill(5.0);
    conf_depth::Controller tied(config);
    const auto tie = tied.step(half);
    CHECK(tie && tie->next_utility == tie->utility);
    CHECK(!tie->stop());

    config.tau_stop = 0.25;
    config.draft_ms = 0.0;
    conf_depth::Controller survival(config);
    const auto a = survival.step(half);
    const auto b = survival.step(half);
    const auto c = survival.step(half);
    CHECK(a && !a->stop());
    CHECK(b && !b->stop() && b->survival == 0.25);
    CHECK(c && c->survival == 0.125 && c->reason == StopReason::low_survival);

    // A jump in verification cost can dominate even perfect acceptance.
    config.verify_ms[2] = 20.0;
    conf_depth::Controller jump(config);
    const auto before = jump.step(std::array{1.0f});
    const auto at = jump.step(std::array{1.0f});
    CHECK(before && !before->stop());
    CHECK(at && at->depth == 2 && at->reason == StopReason::marginal_loss);
}
