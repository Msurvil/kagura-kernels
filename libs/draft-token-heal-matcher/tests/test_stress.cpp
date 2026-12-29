#include "support.hpp"

#include <random>
#include <utility>

namespace test {

token_heal::TokenId add_piece(std::vector<std::string>& pieces, std::string bytes) {
    const auto id = static_cast<token_heal::TokenId>(pieces.size());
    pieces.push_back(std::move(bytes));
    return id;
}

std::string random_bytes(std::mt19937& rng, std::size_t len, unsigned alphabet) {
    std::string bytes(len, '\0');
    for (auto& byte : bytes) {
        byte = static_cast<char>(rng() % alphabet);
    }
    return bytes;
}

void validate(const token_heal::Vocabulary& vocab, const token_heal::Reconciliation& match,
              const Ids& prompt, const Ids& draft, const std::string& suffix, std::size_t rewind) {
    const auto before = test::decode(vocab, prompt);
    const auto proposed = test::decode(vocab, draft);
    const auto tokens = match.reconciled_tokens;
    test::check(match.kept_prompt_tokens == prompt.size() - rewind);
    test::check(test::decode(vocab, tokens) == before + suffix);
    test::check(match.exact_match == (proposed == suffix));
    std::size_t common = 0;
    while (common < (std::min)(proposed.size(), suffix.size()) && proposed[common] == suffix[common]) {
        ++common;
    }
    test::check(match.matched_bytes == common);

    Ids original = prompt;
    original.insert(original.end(), draft.begin(), draft.end());
    const auto difference = std::mismatch(original.begin(), original.end(), tokens.begin(), tokens.end());
    const auto reusable = static_cast<std::size_t>(difference.first - original.begin());
    test::check(match.rollback_token == reusable);
    test::check(match.rollback_byte() == test::decode(vocab, tokens.first(reusable)).size());

    std::vector<std::size_t> offsets{0};
    for (auto id : tokens) {
        offsets.push_back(offsets.back() + vocab.piece(id).size());
    }
    test::check(std::equal(offsets.begin(), offsets.end(),
                           match.token_offsets.begin(), match.token_offsets.end()));
    test::check(match.draft_boundaries.size() == draft.size() + 1);
    auto pos = before.size();
    std::size_t accepted = 0;
    for (std::size_t i = 0; i <= draft.size(); ++i) {
        if (i > 0) {
            pos += vocab.piece(draft[i - 1]).size();
        }
        const auto& point = match.draft_boundaries[i];
        test::check(point.byte_offset == pos);
        if (pos > before.size() + common) {
            test::check(point.token_index == token_heal::DraftBoundary::unmatched);
        } else {
            accepted = i;
            const auto after = std::upper_bound(offsets.begin(), offsets.end(), pos);
            const auto index = static_cast<std::size_t>(after - offsets.begin() - 1);
            test::check(point.token_index == index && point.intra_token == pos - offsets[index]);
        }
    }
    test::check(match.matched_draft_tokens == accepted);
}

void trial(std::mt19937& rng, unsigned iteration) {
    const unsigned alphabet = (iteration % 2 == 0) ? 4 : 256;
    const std::size_t rewind = iteration % 3;
    std::vector<std::string> pieces;
    for (int byte = 0; byte < 256; ++byte) {
        pieces.emplace_back(1, static_cast<char>(byte));
    }
    const auto blank = test::add_piece(pieces, "");
    Ids prompt;
    std::string prefix;
    const auto keep = rng() % 6;
    for (std::size_t i = 0; i < keep + rewind; ++i) {
        const auto bytes = test::random_bytes(rng, rng() % 6, alphabet);
        prompt.push_back(test::add_piece(pieces, bytes));
        if (i >= keep) {
            prefix += bytes;
        }
    }
    Ids draft;
    std::string suffix;
    const auto steps = rng() % 17;
    for (std::size_t i = 0; i < steps; ++i) {
        const auto bytes = test::random_bytes(rng, rng() % 7, alphabet);
        draft.push_back(test::add_piece(pieces, bytes));
        suffix += bytes;
    }
    const auto window = prefix + suffix;
    test::add_piece(pieces, prefix);
    const auto overlap = suffix.empty() ? 0 : 1 + rng() % suffix.size();
    const auto first = test::add_piece(pieces, window.substr(0, prefix.size() + overlap));
    for (int i = 0; i < 25; ++i) {
        pieces.push_back(window.substr(rng() % (window.size() + 1), 1 + rng() % 10));
    }

    const token_heal::Vocabulary vocab(std::move(pieces));
    token_heal::SpeculativeHealReconciler matcher(vocab, 128, 128);
    const auto plan = matcher.prepare(prompt, rewind);
    test::check(plan.prefix_bytes == prefix);
    for (token_heal::TokenId id = 0; id < vocab.size(); ++id) {
        test::check(token_heal::mask_contains(plan.mask, id) == vocab.piece(id).starts_with(prefix));
    }
    const auto healed = matcher.heal(prompt, draft, rewind);
    test::check(healed.has_value());
    test::validate(vocab, *healed, prompt, draft, suffix, rewind);
    Mask mask(vocab.mask_words());
    for (auto step = healed->kept_prompt_tokens; step < healed->reconciled_tokens.size(); ++step) {
        matcher.write_step_mask(step - healed->kept_prompt_tokens, mask);
        const auto id = healed->reconciled_tokens[step];
        test::check(token_heal::mask_contains(mask, id) && !vocab.piece(id).empty());
        if (step == keep) {
            test::check(vocab.piece(id).starts_with(prefix));
        }
    }

    Ids verified{first, blank};
    for (auto i = overlap; i < suffix.size(); ++i) {
        verified.push_back(static_cast<unsigned char>(suffix[i]));
    }
    const auto fixed = matcher.verify(prompt, draft, verified, rewind);
    test::check(fixed.has_value());
    test::validate(vocab, *fixed, prompt, draft, suffix, rewind);

    if (suffix.empty() || iteration % 5 == 0) {
        suffix += '\0';
    } else if (iteration % 5 == 1) {
        suffix.resize(rng() % suffix.size());
    } else {
        suffix[rng() % suffix.size()] ^= 1;
    }
    const auto changed = matcher.reconcile(prompt, draft, suffix, rewind);
    test::check(changed && !changed->exact_match);
    test::validate(vocab, *changed, prompt, draft, suffix, rewind);
}

} // namespace test

int main() {
    std::mt19937 rng(0x5ea123u);
    for (unsigned i = 0; i < 7200; ++i) {
        test::trial(rng, i);
    }
    std::cout << "7200 synthetic vocabularies, 21600 exact round trips\n";
}
