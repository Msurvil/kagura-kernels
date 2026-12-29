#include "trace.hpp"

#include <chrono>
#include <cstdio>
#include <memory>

namespace bench {

using Clock = std::chrono::steady_clock;
using Nanoseconds = std::chrono::duration<double, std::nano>;
static_assert(k + 1 <= 8);

enum class Policy { suffix, neural, hybrid };

// Replay cached target states through a dense output head. Each synthetic
// state is its token's unit-sign row, so greedy decoding recovers the trace.
// The projection batches positions in groups of 1, 4 or 8.
class Target {
    static constexpr std::size_t width = 128;
    std::array<std::array<float, width>, vocabulary> weights_{};

    template<std::size_t lanes>
    dsna::TokenBlock project(std::span<const Token> truth) const {
        std::array<std::array<float, lanes>, width> hidden{};
        for (std::size_t i = 0; i < truth.size(); ++i) {
            for (std::size_t j = 0; j < width; ++j) {
                hidden[j][i] = weights_[truth[i]][j];
            }
        }
        dsna::TokenBlock result{};
        result.size = truth.size();
        std::array<float, lanes> best{};
        for (Token word = 0; word < vocabulary; ++word) {
            std::array<float, lanes> score{};
            for (std::size_t j = 0; j < width; ++j) {
                for (std::size_t i = 0; i < lanes; ++i) {
                    score[i] += weights_[word][j] * hidden[j][i];
                }
            }
            for (std::size_t i = 0; i < lanes; ++i) {
                if (score[i] > best[i]) {
                    best[i] = score[i];
                    result.data[i] = word;
                }
            }
        }
        return result;
    }

public:
    Target() {
        Random rng{9876};
        for (auto& row : weights_) {
            for (auto& x : row) x = (rng.next() >> 23) == 0 ? -1.0f : 1.0f;
        }
    }

    dsna::TokenBlock verify(std::span<const Token> truth) const {
        if (truth.size() == 1) return project<1>(truth);
        if (truth.size() <= 4) return project<4>(truth);
        return project<8>(truth);
    }
};

struct TimedDraft final : dsna::DraftSource {
    explicit TimedDraft(Draft& source) : draft(source) {}
    Draft& draft;
    double ns{};

    std::size_t generate(std::span<const Token> prefix,
                         std::span<Token> output) noexcept override {
        const auto start = Clock::now();
        const auto size = draft.generate(prefix, output);
        ns = Nanoseconds(Clock::now() - start).count();
        return size;
    }
};

struct Result {
    double tokens_per_second{};
    double lookup_ns{};
    double propose_ns{};
    std::size_t steps{};
    std::size_t draft_tokens{};
    dsna::Telemetry telemetry{};
};

std::size_t accepted(std::span<const Token> branch, std::span<const Token> truth) {
    std::size_t n = 0;
    while (n < branch.size() && branch[n] == truth[n]) ++n;
    return n;
}

template<Policy policy, bool profile = false>
Result replay(const Network& network, const Target& target, std::span<const Token> trace) {
    dsna::SuffixIndex index;
    // Fixed scheduling estimates only. Both paths share one greedy target
    // projection, so branching has a low comparison cost in this replay.
    dsna::ProposalArbiter arbiter({60000, 0, 4000, 500});
    Draft draft(network);
    Result result;
    const auto start = Clock::now();
    std::size_t position = 0;
    while (position < trace.size()) {
        const auto width = std::min(k, trace.size() - position);
        dsna::Proposal p{};
        if constexpr (policy == Policy::neural) {
            p.primary.size = draft.generate({}, std::span<Token>(p.primary.data).first(width));
            p.draft_requested = width;
        } else if constexpr (policy == Policy::suffix) {
            const auto matches = index.lookup(width);
            if (matches.size != 0) p.primary = matches.entries.front().tokens;
        } else if constexpr (profile) {
            TimedDraft timed(draft);
            const auto before = Clock::now();
            const auto matches = index.lookup(width);
            const auto after = Clock::now();
            p = arbiter.propose(matches.view(), width, network.confidence(draft.context), timed);
            result.propose_ns += Nanoseconds(Clock::now() - after).count() - timed.ns;
            result.lookup_ns += Nanoseconds(after - before).count();
        } else {
            const auto matches = index.lookup(width);
            p = arbiter.propose(matches.view(), width, network.confidence(draft.context), draft);
        }

        const auto count = std::min(trace.size() - position,
                                    1 + std::max(p.primary.size, p.alternate().size()));
        const auto truth = trace.subspan(position, count);
        const auto verified = target.verify(truth);
        if (!std::equal(truth.begin(), truth.end(), verified.data.begin())) std::abort();
        const auto hits = std::max(bench::accepted(p.primary.view(), verified.view()),
                                   bench::accepted(p.alternate(), verified.view()));
        const auto emitted = std::min(count, hits + 1);
        const auto committed = verified.view().first(emitted);
        if constexpr (policy == Policy::hybrid) {
            const auto outcome = arbiter.observe(p, committed);
            if (outcome.accepted != hits) std::abort();
        }
        if constexpr (policy != Policy::neural) index.append(committed);
        for (const auto token : committed) draft.context.push(token);
        result.draft_tokens += p.draft_requested;
        position += emitted;
        ++result.steps;
    }
    const auto seconds = std::chrono::duration<double>(Clock::now() - start).count();
    result.tokens_per_second = static_cast<double>(trace.size()) / seconds;
    result.lookup_ns /= static_cast<double>(result.steps);
    result.propose_ns /= static_cast<double>(result.steps);
    result.telemetry = arbiter.telemetry();
    return result;
}

bool report(const char* name, const Network& network, const Target& target, const Trace& trace) {
    const auto profile = bench::replay<Policy::hybrid, true>(network, target, trace);
    std::array<double, 3> suffix{}, neural{}, hybrid{};
    for (std::size_t i = 0; i < 3; ++i) {
        suffix[i] = bench::replay<Policy::suffix>(network, target, trace).tokens_per_second;
        neural[i] = bench::replay<Policy::neural>(network, target, trace).tokens_per_second;
        hybrid[i] = bench::replay<Policy::hybrid>(network, target, trace).tokens_per_second;
    }
    std::sort(suffix.begin(), suffix.end());
    std::sort(neural.begin(), neural.end());
    std::sort(hybrid.begin(), hybrid.end());
    const auto& t = profile.telemetry;
    const auto code = std::count_if(trace.begin(), trace.end(), [](Token x) { return x >= code_start; });
    std::printf("%s  tokens=%zu  code=%.1f%%  K=%zu\n", name, trace.size(),
                100.0 * static_cast<double>(code) / static_cast<double>(trace.size()), k);
    std::printf("  ns/step  lookup %.1f  arbitration %.1f  combined %.1f\n",
                profile.lookup_ns, profile.propose_ns, profile.lookup_ns + profile.propose_ns);
    std::printf("  median tok/s  suffix %.1f  neural %.1f  hybrid %.1f\n", suffix[1], neural[1], hybrid[1]);
    std::printf("  hybrid gain  vs suffix %+.2f%%  vs neural %+.2f%%\n",
                100 * (hybrid[1] / suffix[1] - 1), 100 * (hybrid[1] / neural[1] - 1));
    std::printf("  steps=%zu  calls skipped=%zu  draft tokens=%zu  trees=%zu  stitched tokens=%zu\n",
                profile.steps, static_cast<std::size_t>(t.neural_calls_avoided), profile.draft_tokens,
                static_cast<std::size_t>(t.tree_steps), static_cast<std::size_t>(t.hybrid_stitched_tokens));
    std::printf("  accepted  suffix=%zu  neural=%zu  estimated draft savings after branch cost=%.2f ms\n",
                static_cast<std::size_t>(t.suffix_accepted), static_cast<std::size_t>(t.neural_accepted),
                t.net_latency_saved_ns * 1e-6);
    return hybrid[1] > std::max(suffix[1], neural[1]);
}

} // namespace bench

int main(int argc, char** argv) {
    const bool check = argc == 2 && std::string_view(argv[1]) == "--check";
    if (argc > 1 && !check) {
        std::fputs("usage: arbiter_bench [--check]\n", stderr);
        return 2;
    }
    bench::Generator data(145);
    const auto train = data.make(5, 50);
    const auto validation = data.make(4, 50);
    const auto network = std::make_unique<bench::Network>(train, validation);
    const auto target = std::make_unique<bench::Target>();
    std::puts("CPU replay, synthetic target states, median of three end-to-end runs");
    const bool balanced = bench::report("balanced", *network, *target, data.make(16, 38));
    const bool prose = bench::report("prose-heavy", *network, *target, data.make(16, 72));
    return check && !(balanced && prose) ? 1 : 0;
}
