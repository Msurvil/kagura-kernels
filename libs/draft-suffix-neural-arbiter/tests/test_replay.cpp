#include "support.hpp"

#include <vector>

namespace test {

struct Sequential final : dsna::DraftSource {
    dsna::Token previous{};
    std::size_t generate(std::span<const dsna::Token> prefix,
                         std::span<dsna::Token> output) noexcept override {
        auto current = prefix.empty() ? previous : prefix.back();
        for (auto& token : output) {
            token = ++current;
        }
        return output.size();
    }
};

dsna::Telemetry replay(std::span<const dsna::Token> trace) {
    dsna::SuffixIndex index;
    dsna::ProposalArbiter arbiter;
    test::Sequential draft;
    std::size_t emitted = 0;
    while (emitted < trace.size()) {
        const auto k = std::min<std::size_t>(6, trace.size() - emitted);
        const auto matches = index.lookup(k);
        const auto hint = draft.previous < 100 ? 0.15 : 0.97;
        const auto p = arbiter.propose(matches.view(), k, hint, draft);
        const auto truth = trace.subspan(emitted, k);
        const auto out = arbiter.observe(p, truth);
        const auto path = out.chose_alternate ? p.alternate() : p.primary.view();
        CHECK(out.accepted <= path.size());
        CHECK(out.accepted == out.suffix_accepted + out.neural_accepted);
        if (out.accepted < path.size()) {
            CHECK(path[out.accepted] != truth[out.accepted]);
        }
        for (const auto token : path.first(out.accepted)) {
            CHECK(token == trace[emitted]);
            index.push(token);
            ++emitted;
        }
        if (emitted < trace.size()) {
            index.push(trace[emitted++]);
        }
        draft.previous = trace[emitted - 1];
    }
    const auto& t = arbiter.telemetry();
    CHECK(t.steps == t.neural_calls + t.neural_calls_avoided);
    CHECK(t.neural_calls_avoided > 300 && t.neural_calls > 300);
    CHECK(t.suffix_accepted > 5000 && t.neural_accepted > 5000);
    CHECK(t.net_latency_saved_ns > 0);
    const auto produced = t.suffix_accepted + t.neural_accepted + t.steps;
    CHECK(produced == trace.size() || produced == trace.size() + 1);
    return t;
}

} // namespace test

int main() {
    std::vector<dsna::Token> trace;
    for (dsna::Token block = 0; block < 64; ++block) {
        for (dsna::Token i = 0; i < 256; ++i) {
            trace.push_back(i == 123 ? block : (i * 7) % 59);
        }
        for (dsna::Token i = 0; i < 256; ++i) {
            trace.push_back(1000 + block * 256 + i);
        }
    }
    const auto a = test::replay(trace);
    const auto b = test::replay(trace);
    CHECK(a.steps == b.steps && a.suffix_accepted == b.suffix_accepted);
    CHECK(a.neural_accepted == b.neural_accepted && a.neural_calls == b.neural_calls);
    CHECK(test::close(a.net_latency_saved_ns, b.net_latency_saved_ns));
}
