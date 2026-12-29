#include "check.hpp"
#include "prompt_skip/gate.hpp"

#include <array>
#include <limits>

namespace ps = prompt_skip;

int main() {
    constexpr std::array<std::size_t, 6> windows{0, 1, 4, 25, 65,
                                                std::numeric_limits<std::size_t>::max()};
    ps::Config c{4, 2, 16, 0, 0, 0.0};
    for (auto sinks : windows) {
        for (auto tail : windows) {
            c.sink_k = sinks;
            c.tail_w = tail;
            ps::Gate gate(c, 64);
            for (std::size_t n = 0; n <= 64; ++n) {
                for (std::size_t l = 0; l < c.num_layers; ++l) {
                    const auto plan = gate.route(n, l);
                    const auto& info = plan.diagnostics;
                    CHECK(plan.keep_mask.size() == n);
                    CHECK(info.sinks == std::min(n, sinks));
                    CHECK(info.tail == std::min(n, std::max(tail, std::size_t{1})));
                    const bool eligible = n >= 16 && l >= 2;
                    std::size_t count = 0;
                    std::size_t middle = 0;
                    for (std::size_t i = 0; i < n; ++i) {
                        const bool guard = i < sinks || n - i <= tail || i == n - 1;
                        middle += !guard;
                        const bool keep = guard || !eligible;
                        CHECK(plan.keep_mask[i] == keep);
                        if (keep) {
                            CHECK(count < plan.indices.size());
                            CHECK(plan.indices[count++] == i);
                        }
                    }
                    CHECK(count == plan.indices.size());
                    CHECK(info.middle == middle);
                    CHECK(info.kept_middle == (eligible ? 0 : middle));
                    CHECK(plan.skipped() == middle - info.kept_middle);
                    CHECK(info.retained_salience == (plan.skipped() ? 0.0 : 1.0));
                    CHECK(info.reason == (l < 2 ? ps::Reason::early_layer :
                          n < 16 ? ps::Reason::short_prompt :
                          !middle ? ps::Reason::protected_only : ps::Reason::routed));
                }
            }
        }
    }

    c = {4, 4, 0, 0, 1, 0.5};
    CHECK(ps::Gate(c, 64).route(64, 3).skipped() == 0);
    c.skip_start_layer = 0;
    c.require_exact_logits = true;
    ps::Gate strict(c, 64);
    CHECK(strict.route(64, 0).diagnostics.reason == ps::Reason::exact_logits);
    CHECK(strict.route(64, 3).skipped() == 0);
    c.require_exact_logits = false;
    c.keep_ratio = 1.0;
    CHECK(ps::Gate(c, 64).route(64, 0).diagnostics.reason == ps::Reason::keep_all);
    CHECK(ps::Gate(c, 0).route(0, 0).indices.empty());
}
