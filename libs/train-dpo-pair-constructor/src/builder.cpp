#include "detail.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace dpo {
namespace {

void validate(const Config& c) {
    if ((c.strategy != Strategy::BestVsWorst && c.strategy != Strategy::BestVsHardNegative &&
         c.strategy != Strategy::AllValidMargins) ||
        !std::isfinite(c.min_margin) || c.min_margin < 0.0 ||
        !(c.max_len_bias >= 0.0 && c.max_len_bias <= 1.0) ||
        !(c.validation_fraction >= 0.0 && c.validation_fraction <= 1.0)) {
        throw std::invalid_argument("Invalid DPO pairing configuration");
    }
}

void validate(const Candidate& c) {
    if (c.id.empty() || c.prompt_hash.empty() || !std::isfinite(c.score) ||
        (c.verification != Verification::Unknown && c.verification != Verification::Passed &&
         c.verification != Verification::Failed)) {
        throw std::invalid_argument("Invalid candidate ID, hash, score or verification");
    }
    if (!detail::valid_utf8(c.id) || !detail::valid_utf8(c.prompt_hash) ||
        !detail::valid_utf8(c.completion) || !detail::valid_utf8(c.prompt) ||
        !detail::valid_utf8(c.stratum)) {
        throw std::invalid_argument("Invalid UTF-8 in candidate");
    }
}

// Explicit integer arithmetic keeps the split and sample independent of
// implementation-defined string hashes and distribution algorithms.
std::uint64_t mix(std::uint64_t x) noexcept {
    x ^= x >> 31;
    x *= 0x9e3779b97f4a7c15ULL;
    x ^= x >> 27;
    x *= 0xd6e8feb86659fd93ULL;
    return x ^ (x >> 32);
}

std::uint64_t prompt_key(std::string_view hash, std::uint64_t seed) noexcept {
    auto key = mix(seed ^ hash.size());
    for (char byte : hash) {
        key = mix(key + static_cast<unsigned char>(byte) + 1);
    }
    return key;
}

std::uint64_t draw(std::uint64_t& state, std::uint64_t bound) noexcept {
    // Discard the short residue at the start of the 64-bit range.
    const auto skip = (std::uint64_t{0} - bound) % bound;
    for (;;) {
        state += 0xa0761d6478bd642fULL;
        const auto value = mix(state);
        if (value >= skip) {
            return value % bound;
        }
    }
}

bool higher(const Candidate* a, const Candidate* b) noexcept {
    return a->score != b->score ? a->score > b->score : a->id < b->id;
}

// Rows arrive ordered by ID. Check all duplicate IDs before removing aliases.
std::span<const Candidate*> canonicalize(std::span<const Candidate*> rows) {
    const Candidate& first = *rows.front();
    for (std::size_t i = 1; i < rows.size(); ++i) {
        const Candidate& row = *rows[i];
        if (row.prompt != first.prompt || row.stratum != first.stratum) {
            throw std::invalid_argument("Conflicting prompt or stratum for one prompt hash");
        }
        if (row.id == rows[i - 1]->id && row != *rows[i - 1]) {
            throw std::invalid_argument("Conflicting candidates with the same prompt hash and ID");
        }
    }
    std::sort(rows.begin(), rows.end(), [](const Candidate* a, const Candidate* b) {
        return a->completion != b->completion ? a->completion < b->completion : higher(a, b);
    });
    const auto last = std::unique(rows.begin(), rows.end(), [](const Candidate* a, const Candidate* b) {
        return a->completion == b->completion;
    });
    std::sort(rows.begin(), last, higher);
    return rows.first(static_cast<std::size_t>(last - rows.begin()));
}

bool eligible(const Candidate& chosen, const Candidate& rejected, const Config& config) {
    if (chosen.score <= rejected.score ||
        length_bias(chosen.length, rejected.length) > config.max_len_bias) {
        return false;
    }
    const double gap = chosen.score - rejected.score;
    if (!std::isfinite(gap)) {
        throw std::overflow_error("Score margin exceeds the double range");
    }
    return gap >= config.min_margin;
}

} // namespace

void Builder::reserve(std::size_t candidates, std::size_t pairs) {
    rows_.reserve(candidates);
    groups_.reserve(candidates / 2);
    pairs_.reserve(pairs);
}

DatasetView Builder::build(std::span<const Candidate> candidates, const Config& config) & {
    validate(config);
    rows_.clear();
    groups_.clear();
    pairs_.clear();
    rows_.reserve(candidates.size());
    for (const Candidate& row : candidates) {
        validate(row);
        rows_.push_back(&row);
    }
    std::sort(rows_.begin(), rows_.end(), [](const Candidate* a, const Candidate* b) {
        return a->prompt_hash != b->prompt_hash ? a->prompt_hash < b->prompt_hash : a->id < b->id;
    });

    Diagnostics stats;
    stats.input_candidates = candidates.size();
    for (std::size_t begin = 0; begin < rows_.size();) {
        std::size_t end = begin + 1;
        while (end < rows_.size() && rows_[begin]->prompt_hash == rows_[end]->prompt_hash) {
            ++end;
        }
        const auto group = canonicalize(std::span(rows_).subspan(begin, end - begin));
        ++stats.input_prompts;
        stats.unique_candidates += group.size();
        if (group.size() >= 2 && config.max_pairs_per_prompt != 0) {
            select(group, config);
        }
        begin = end;
    }
    stats.covered_prompts = groups_.size();
    stats.validation_prompts = split(config.validation_fraction);
    detail::summarize(pairs_, stats);
    return {pairs_, stats};
}

void Builder::select(std::span<const Candidate*> group, const Config& config) {
    const auto begin = pairs_.size();
    const auto key = prompt_key(group.front()->prompt_hash, config.seed);
    double largest = 0.0;
    if (config.strategy == Strategy::AllValidMargins) {
        std::uint64_t state = mix(key ^ 0x15541e787d86a235ULL);
        std::uint64_t count = 0;
        double mass = 0.0;
        for (std::size_t i = 0; i + 1 < group.size(); ++i) {
            const auto* chosen = group[i];
            if (chosen->verification == Verification::Failed) {
                continue;
            }
            for (std::size_t j = i + 1; j < group.size(); ++j) {
                const auto* rejected = group[j];
                if (!eligible(*chosen, *rejected, config)) {
                    continue;
                }
                Pair pair{chosen, rejected};
                // Accumulate sum(gap) / largest without overflowing the sum.
                const double gap = pair.margin();
                if (gap > largest) {
                    mass *= largest / gap;
                    largest = gap;
                }
                mass += gap / largest;
                ++count;
                if (count <= config.max_pairs_per_prompt) {
                    pairs_.push_back(pair);
                } else if (const auto slot = draw(state, count); slot < config.max_pairs_per_prompt) {
                    pairs_[begin + static_cast<std::size_t>(slot)] = pair;
                }
            }
        }
        if (count == 0) {
            return;
        }
        // Each of N eligible pairs has inclusion probability K/N. Correct
        // its margin-proportional share of the prompt loss by the inverse.
        const auto retained = static_cast<double>(pairs_.size() - begin);
        const double correction = static_cast<double>(count) / retained;
        for (std::size_t i = begin; i < pairs_.size(); ++i) {
            auto& pair = pairs_[i];
            pair.weight = std::max(std::numeric_limits<double>::denorm_min(),
                                   correction * (pair.margin() / largest) / mass);
        }
    } else {
        const auto best = std::find_if(group.begin(), group.end(), [](const Candidate* row) {
            return row->verification != Verification::Failed;
        });
        if (best == group.end()) {
            return;
        }
        const Candidate* selected = nullptr;
        for (auto it = best + 1; it != group.end(); ++it) {
            if (!eligible(**best, **it, config)) {
                continue;
            }
            if (config.strategy == Strategy::BestVsWorst) {
                if (!selected || (*it)->score < selected->score) {
                    selected = *it;
                }
            } else if ((*it)->verification == Verification::Failed) {
                selected = *it;
                break;
            } else if (!selected) {
                selected = *it;
            }
        }
        if (!selected) {
            return;
        }
        pairs_.push_back({*best, selected});
        largest = pairs_.back().margin();
    }
    const auto bucket = group.front()->stratum.empty() ? detail::margin_bin(largest) : 0;
    groups_.push_back({begin, pairs_.size(), bucket, mix(key ^ 0xb652481ba9709533ULL)});
}

std::size_t Builder::split(double fraction) {
    const auto total = static_cast<double>(groups_.size());
    const auto target = static_cast<std::size_t>(std::round(fraction * total));
    if (target == 0) {
        return 0;
    }
    if (target == groups_.size()) {
        for (Pair& pair : pairs_) {
            pair.split = Split::Validation;
        }
        return target;
    }

    // Only the group descriptors move. Output stays in prompt hash order.
    const auto stratum = [&](const Group& g) {
        return std::tuple{pairs_[g.begin].chosen->stratum, g.bucket};
    };
    const auto rank = [&](const Group& g) {
        return std::tuple{g.rank, pairs_[g.begin].chosen->prompt_hash};
    };
    std::sort(groups_.begin(), groups_.end(), [&](const Group& a, const Group& b) {
        return stratum(a) != stratum(b) ? stratum(a) < stratum(b) : rank(a) < rank(b);
    });
    const auto assign = [&](const Group& group) {
        for (auto i = group.begin; i < group.end; ++i) {
            pairs_[i].split = Split::Validation;
        }
    };

    // Take each stratum's floor quota, then distribute remaining slots by
    // largest remainder. Reuse the consumed prefix for the next contenders.
    std::size_t assigned = 0;
    std::size_t contenders = 0;
    for (std::size_t first = 0; first < groups_.size();) {
        std::size_t last = first + 1;
        while (last < groups_.size() && stratum(groups_[first]) == stratum(groups_[last])) {
            ++last;
        }
        const double quota = fraction * static_cast<double>(last - first);
        const auto whole = static_cast<std::size_t>(quota);
        for (std::size_t i = first; i < first + whole; ++i) {
            assign(groups_[i]);
        }
        assigned += whole;
        if (whole < last - first) {
            auto next = groups_[first + whole];
            next.remainder = quota - static_cast<double>(whole);
            groups_[contenders++] = next;
        }
        first = last;
    }
    const auto pending = std::span(groups_).first(contenders);
    std::sort(pending.begin(), pending.end(), [&](const Group& a, const Group& b) {
        return a.remainder != b.remainder ? a.remainder > b.remainder : rank(a) < rank(b);
    });
    for (std::size_t i = 0; assigned < target; ++i, ++assigned) {
        assign(pending[i]);
    }
    return assigned;
}

} // namespace dpo
