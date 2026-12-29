#include <dsna/arbiter.hpp>

#include <cmath>

namespace dsna {
namespace {

double confidence(double hint) noexcept {
    return std::isnan(hint) ? 0.5 : std::clamp(hint, 0.0, 1.0);
}

double suffix_prior(const Candidate& c) noexcept {
    if (c.match_len < min_match || c.match_len > max_match) {
        return 0;
    }
    const auto repeats = std::min<std::size_t>(c.freq_count, 5);
    return 0.56 + 0.025 * static_cast<double>(c.match_len)
           + 0.004 * static_cast<double>(repeats > 0 ? repeats - 1 : 0)
           - (c.recency_dist > 4096 ? 0.04 : 0.0);
}

std::size_t common(std::span<const Token> a, std::span<const Token> b) noexcept {
    std::size_t n = 0;
    while (n < std::min(a.size(), b.size()) && a[n] == b[n]) {
        ++n;
    }
    return n;
}

// probability[i] is P(the first i tokens all survive verification).
struct Curve {
    std::array<double, max_draft + 1> probability{1.0};
    std::array<double, max_draft + 1> expected{};

    void extend(std::size_t i, double conditional) noexcept {
        probability[i] = probability[i - 1] * conditional;
        expected[i] = expected[i - 1] + probability[i];
    }
};

// Approximate the second branch's contribution by the tokens it can
// rescue when the stronger branch fails on the very first token.
double tree_score(const Curve& suffix, std::size_t length,
                  const Curve& neural, std::size_t drafted) noexcept {
    const auto s = suffix.expected[length];
    const auto d = neural.expected[drafted];
    const double miss = 1.0 - (s > d ? suffix.probability[1] : neural.probability[1]);
    const double tree = std::max(s, d) + miss * std::min(s, d);
    return std::min(tree, static_cast<double>(std::max(length, drafted)));
}

enum class Plan { suffix, neural, stitch, tree };

struct Choice {
    Plan plan = Plan::neural;
    double throughput{};
    double expected{};
    std::size_t prefix{};

    void consider(Plan option, double accepted, double ns, std::size_t length = 0) noexcept {
        // The target can also emit one correction or bonus token.
        const double rate = (1.0 + accepted) / ns;
        if (rate > throughput) {
            *this = {option, rate, accepted, length};
        }
    }
};

} // namespace

ProposalArbiter::ProposalArbiter(Costs costs) noexcept : costs_(costs) {
    if (!std::isfinite(costs.verify_ns) || costs.verify_ns <= 0 ||
        !std::isfinite(costs.draft_call_ns) || costs.draft_call_ns < 0 ||
        !std::isfinite(costs.draft_token_ns) || costs.draft_token_ns < 0 ||
        !std::isfinite(costs.extra_branch_ns) || costs.extra_branch_ns < 0) {
        costs_ = {};
    }
}

void ProposalArbiter::reset() noexcept {
    table_ = {};
    telemetry_ = {};
}

double ProposalArbiter::Counter::mean(double prior) const noexcept {
    return (hits + 4.0 * prior) / (trials + 4.0);
}

void ProposalArbiter::Counter::record(bool success) noexcept {
    if (trials == 256) {
        trials /= 2;
        hits /= 2;
    }
    ++trials;
    if (success) {
        ++hits;
    }
}

std::size_t ProposalArbiter::bin(double hint) noexcept {
    return std::min(static_cast<std::size_t>(confidence(hint) * bins), bins - 1);
}

Rates ProposalArbiter::rates(const Candidate& candidate, double neural_conf,
                             std::size_t offset) const noexcept {
    if (offset >= max_draft || candidate.match_len > max_match) {
        return {};
    }
    const auto& cell = table_[candidate.match_len][bin(neural_conf)];
    const auto& s = cell.suffix[offset];
    const auto& n = cell.neural[offset];
    return {s.mean(suffix_prior(candidate)), n.mean(confidence(neural_conf)), s.trials, n.trials};
}

Proposal ProposalArbiter::propose(std::span<const Candidate> matches, std::size_t k,
                                 double neural_conf, DraftSource& draft) const noexcept {
    Proposal p{};
    k = std::min(k, max_draft);
    if (k == 0) {
        return p;
    }
    p.requested = k;
    p.neural_conf = confidence(neural_conf);
    const auto bucket = bin(p.neural_conf);

    // Retain the candidate with the most expected usable suffix tokens.
    Curve suffix;
    for (const auto& candidate : matches) {
        const auto n = candidate.match_len;
        const auto length = std::min(candidate.tokens.size, k);
        if (length == 0 || n < min_match || n > max_match) {
            continue;
        }
        const auto& history = table_[n][bucket].suffix;
        const double prior = suffix_prior(candidate);
        Curve curve;
        for (std::size_t i = 1; i <= length; ++i) {
            curve.extend(i, history[i - 1].mean(prior));
        }
        if (curve.expected[length] > suffix.expected[p.suffix.tokens.size]) {
            p.suffix = candidate;
            p.suffix.tokens.size = length;
            suffix = curve;
        }
    }

    const auto length = p.suffix.tokens.size;
    const auto& history = table_[p.suffix.match_len][bucket].neural;
    Curve neural;
    for (std::size_t i = 1; i <= k; ++i) {
        neural.extend(i, history[i - 1].mean(p.neural_conf));
    }

    Choice best;
    const double full_cost = costs_.verify_ns + costs_.draft_ns(k);
    best.consider(Plan::neural, neural.expected[k], full_cost);
    if (length != 0) {
        best.consider(Plan::suffix, suffix.expected[length], costs_.verify_ns, length);
        for (std::size_t i = 1; i <= length && i < k && suffix.probability[i] >= 0.80; ++i) {
            const double accepted = suffix.expected[i] + suffix.probability[i] * neural.expected[k - i];
            best.consider(Plan::stitch, accepted, costs_.verify_ns + costs_.draft_ns(k - i), i);
        }

        best.consider(Plan::tree, tree_score(suffix, length, neural, k),
                      full_cost + costs_.extra_branch_ns);
    }

    p.expected_accepted = best.expected;
    p.suffix_prefix = best.prefix;
    const auto use_suffix = [&] {
        p.mode = Mode::SuffixOnly;
        p.primary = p.suffix.tokens;
        p.suffix_prefix = length;
        p.expected_accepted = suffix.expected[length];
    };
    if (best.plan == Plan::suffix) {
        use_suffix();
        return p;
    }

    auto buffer = std::span<Token>(p.primary.data);
    std::copy_n(p.suffix.tokens.data.begin(), best.prefix, buffer.begin());
    p.draft_requested = k - best.prefix;
    const auto written = draft.generate(buffer.first(best.prefix),
                                        buffer.subspan(best.prefix, p.draft_requested));
    p.draft_written = std::min(written, p.draft_requested);
    p.primary.size = best.prefix + p.draft_written;
    p.mode = best.prefix == 0 ? Mode::NeuralOnly : Mode::HybridStitch;

    if (p.draft_written < p.draft_requested) {
        p.expected_accepted = suffix.expected[best.prefix]
                            + suffix.probability[best.prefix] * neural.expected[p.draft_written];
    }
    if (p.draft_written == 0 && length != 0) {
        use_suffix();
    } else if (best.plan == Plan::tree) {
        const auto shared = common(p.primary.view(), p.suffix.tokens.view());
        if (shared < std::min(p.primary.size, length)) {
            p.mode = Mode::HybridStitch;
            p.two_branches = true;
            if (p.draft_written < k) {
                p.expected_accepted = tree_score(suffix, length, neural, p.draft_written);
            }
        } else if (length > p.primary.size) {
            use_suffix();
        } else {
            p.expected_accepted = neural.expected[p.primary.size];
        }
    }
    return p;
}

void ProposalArbiter::learn(History& history, std::span<const Token> attempted,
                            std::span<const Token> truth) noexcept {
    for (std::size_t i = 0; i < std::min(attempted.size(), truth.size()); ++i) {
        const bool success = attempted[i] == truth[i];
        history[i].record(success);
        if (!success) {
            break;
        }
    }
}

Outcome ProposalArbiter::observe(const Proposal& p, std::span<const Token> verified,
                                 std::span<const Token> shadow_neural, double overhead_ns) noexcept {
    Outcome out{};
    if (verified.empty() || p.requested == 0 || p.requested > max_draft ||
        p.suffix.match_len > max_match || p.suffix_prefix > p.primary.view().size()) {
        return out;
    }

    const auto primary = p.primary.view();
    const auto suffix = p.suffix.tokens.view();
    const auto primary_hits = common(primary, verified);
    const auto suffix_hits = common(suffix, verified);
    out.chose_alternate = p.two_branches && suffix_hits > primary_hits;
    out.accepted = out.chose_alternate ? suffix_hits : primary_hits;
    out.suffix_accepted = out.chose_alternate ? suffix_hits : std::min(primary_hits, p.suffix_prefix);
    out.neural_accepted = out.accepted - out.suffix_accepted;

    auto& cell = table_[p.suffix.match_len][bin(p.neural_conf)];
    learn(cell.suffix, suffix, verified);
    // A draft after a rejected prefix was conditioned on the wrong context.
    if (p.mode == Mode::HybridStitch && !p.two_branches && primary_hits >= p.suffix_prefix) {
        learn(cell.neural, primary.subspan(p.suffix_prefix), verified.subspan(p.suffix_prefix));
    } else {
        learn(cell.neural, p.root_draft(), verified);
    }

    auto& t = telemetry_;
    ++t.steps;
    t.suffix_accepted += out.suffix_accepted;
    t.neural_accepted += out.neural_accepted;
    if (p.two_branches) {
        ++t.tree_steps;
        t.alternate_wins += out.chose_alternate;
    } else if (p.mode == Mode::HybridStitch) {
        t.hybrid_stitched_tokens += out.accepted;
    }
    t.neural_calls += p.draft_requested != 0;
    t.neural_calls_avoided += p.draft_requested == 0;
    if (!suffix.empty()) {
        ++t.suffix_observations;
        t.counterfactual_suffix_accepted += suffix_hits;
    }
    if (shadow_neural.empty()) {
        shadow_neural = p.root_draft();
    }
    if (!shadow_neural.empty()) {
        ++t.neural_observations;
        t.counterfactual_neural_accepted += common(
            shadow_neural.first(std::min(p.requested, shadow_neural.size())), verified);
    }
    t.net_latency_saved_ns += costs_.draft_ns(p.requested) - costs_.draft_ns(p.draft_requested)
        - (p.two_branches ? costs_.extra_branch_ns : 0.0)
        - (std::isfinite(overhead_ns) ? std::max(0.0, overhead_ns) : 0.0);
    return out;
}

} // namespace dsna
