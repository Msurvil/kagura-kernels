// SPDX-License-Identifier: MIT
#include "bpe_fast_trie.hpp"

#include <algorithm>
#include <bit>
#include <climits>
#include <stdexcept>

namespace bpe {
namespace {

static_assert(CHAR_BIT == 8);
constexpr auto index_limit = std::numeric_limits<std::uint32_t>::max();

constexpr unsigned char byte_of(char c) noexcept {
    return static_cast<unsigned char>(c);
}

constexpr std::uint64_t pair_key(TokenId left, TokenId right) noexcept {
    return (static_cast<std::uint64_t>(left) << 32) | static_cast<std::uint32_t>(right);
}

} // namespace

Tokenizer::Tokenizer(std::span<const Token> vocab, std::span<const Merge> merges) {
    if (vocab.size() > static_cast<std::size_t>(std::numeric_limits<TokenId>::max())) {
        throw std::length_error("too many tokens");
    }
    std::size_t total = 0;
    for (const auto& token : vocab) {
        if (token.bytes.empty()) {
            throw std::invalid_argument("empty token");
        }
        if (token.bytes.size() > index_limit - total) {
            throw std::length_error("vocabulary byte pool exceeds 32-bit offsets");
        }
        total += token.bytes.size();
    }

    blob_.reserve(total);
    offsets_.reserve(vocab.size() + 1);
    flags_.reserve(vocab.size());
    offsets_.push_back(0);
    for (const auto& token : vocab) {
        blob_.append(token.bytes);
        offsets_.push_back(static_cast<Index>(blob_.size()));
        flags_.push_back(token.special ? special : 0);
        if (token.special) {
            special_starts_[byte_of(token.bytes.front())] = true;
        }
    }
    build_trie(vocab);
    for (unsigned int byte = 0; byte < 256; ++byte) {
        const auto node = step(ordinary_root, static_cast<unsigned char>(byte));
        if (node == 0 || trie_[node].terminal < 0) {
            throw std::invalid_argument("missing ordinary single-byte token");
        }
    }
    build_rules(merges);
}

std::string_view Tokenizer::bytes(TokenId id) const {
    const auto i = static_cast<Index>(id);
    if (i >= flags_.size()) {
        throw std::out_of_range("invalid token ID");
    }
    return {blob_.data() + offsets_[i], offsets_[i + 1] - offsets_[i]};
}

bool Tokenizer::is_special(TokenId id) const {
    return (flags_.at(static_cast<Index>(id)) & special) != 0;
}

void Tokenizer::build_trie(std::span<const Token> vocab) {
    // A sorted range shares its prefix. Partitioning it by the next byte
    // builds the double array directly, without a temporary pointer trie.
    struct Key {
        std::string_view bytes;
        TokenId id;
    };
    std::vector<Key> keys;
    keys.reserve(vocab.size());
    for (std::size_t i = 0; i < vocab.size(); ++i) {
        keys.push_back({vocab[i].bytes, static_cast<TokenId>(i)});
    }
    const auto middle = std::partition(keys.begin(), keys.end(),
        [this](const Key& key) { return !is_special(key.id); });
    const auto less = [](const Key& a, const Key& b) { return a.bytes < b.bytes; };
    std::sort(keys.begin(), middle, less);
    std::sort(middle, keys.end(), less);

    struct Work {
        std::size_t first, end, depth;
        Index node;
    };
    struct Group {
        std::size_t first;
        unsigned int label;
    };
    const auto split = static_cast<std::size_t>(middle - keys.begin());
    std::vector<Work> stack{{split, keys.size(), 0, special_root}, {0, split, 0, ordinary_root}};
    trie_.resize(3);
    trie_[ordinary_root].check = ordinary_root;
    trie_[special_root].check = special_root;
    // Single-child nodes fill gaps left behind by wider branches.
    std::size_t single = 3, branch = 3;
    std::array<Group, 256> groups;
    while (!stack.empty()) {
        auto [first, end, depth, node] = stack.back();
        stack.pop_back();
        if (first < end && keys[first].bytes.size() == depth) {
            trie_[node].terminal = keys[first++].id;
            if (first < end && keys[first].bytes.size() == depth) {
                throw std::invalid_argument("duplicate token in the same class");
            }
        }
        if (first == end) {
            continue;
        }
        std::size_t count = 0;
        for (auto i = first; i < end; ++i) {
            const auto label = byte_of(keys[i].bytes[depth]);
            if (count == 0 || groups[count - 1].label != label) {
                groups[count++] = {i, label};
            }
        }

        const auto low = groups[0].label;
        const auto high = groups[count - 1].label;
        auto& cursor = count == 1 ? single : branch;
        std::size_t base = std::max(cursor, std::size_t{3} + low) - low;
        for (;; ++base) {
            if (base >= index_limit - high) {
                throw std::length_error("double array exceeds 32-bit offsets");
            }
            std::size_t j = 0;
            for (; j < count; ++j) {
                const auto slot = base + groups[j].label;
                if (slot < trie_.size() && trie_[slot].check != 0) {
                    break;
                }
            }
            if (j == count) {
                break;
            }
        }
        cursor = base + low + 1;
        if (trie_.size() <= base + high) {
            trie_.resize(base + high + 1);
        }
        trie_[node].base = static_cast<Index>(base);
        for (std::size_t j = 0; j < count; ++j) {
            const auto child = static_cast<Index>(base + groups[j].label);
            trie_[child].check = node;
            const auto limit = j + 1 == count ? end : groups[j + 1].first;
            stack.push_back({groups[j].first, limit, depth + 1, child});
        }
    }
    trie_.shrink_to_fit();
}

Tokenizer::Index Tokenizer::step(Index node, unsigned char byte) const noexcept {
    const auto base = trie_[node].base;
    if (base == 0 || byte >= trie_.size() - base) {
        return 0;
    }
    const auto child = base + byte;
    return trie_[child].check == node ? child : 0;
}

TokenId Tokenizer::piece_id(std::string_view piece) const noexcept {
    auto node = ordinary_root;
    for (const char c : piece) {
        node = step(node, byte_of(c));
        if (node == 0) {
            return -1;
        }
    }
    return trie_[node].terminal;
}

TokenId Tokenizer::longest_special(std::string_view input) const noexcept {
    auto node = special_root;
    TokenId best = -1;
    for (const char c : input) {
        node = step(node, byte_of(c));
        if (node == 0) {
            break;
        }
        if (trie_[node].terminal >= 0) {
            best = trie_[node].terminal;
        }
    }
    return best;
}

void Tokenizer::build_rules(std::span<const Merge> merges) {
    if (merges.empty()) {
        return;
    }
    // Power-of-two table with load <= 1/2 and -1 as the vacant result.
    if (merges.size() > rules_.max_size() / 4) {
        throw std::length_error("too many merges");
    }
    rules_.resize(std::bit_ceil(2 * merges.size()));
    for (const auto& m : merges) {
        for (auto id : {m.left, m.right, m.result}) {
            if (static_cast<Index>(id) >= vocab_size() || is_special(id)) {
                throw std::invalid_argument("merge requires ordinary token IDs");
            }
        }
        const auto left = bytes(m.left), right = bytes(m.right), result = bytes(m.result);
        if (!result.starts_with(left) || result.substr(left.size()) != right) {
            throw std::invalid_argument("merge result must concatenate operands");
        }
        const auto key = pair_key(m.left, m.right);
        auto& rule = rules_[rule_slot(key)];
        if (rule.result >= 0) {
            throw std::invalid_argument("duplicate merge pair");
        }
        rule = {key, m.rank, m.result};
        flags_[static_cast<Index>(m.left)] |= has_merges;
    }
}

std::size_t Tokenizer::rule_slot(std::uint64_t key) const noexcept {
    const auto mask = rules_.size() - 1;
    const auto mixed = key * 0x9e3779b97f4a7c15ULL;
    auto slot = static_cast<std::size_t>(mixed ^ (mixed >> 32)) & mask;
    while (rules_[slot].result >= 0 && rules_[slot].key != key) {
        slot = (slot + 1) & mask;
    }
    return slot;
}

const Tokenizer::Rule* Tokenizer::find_rule(TokenId left, TokenId right) const noexcept {
    if ((flags_[static_cast<Index>(left)] & has_merges) == 0) {
        return nullptr;
    }
    const auto& rule = rules_[rule_slot(pair_key(left, right))];
    return rule.result < 0 ? nullptr : &rule;
}

void Scratch::reserve(std::size_t input_bytes) {
    if (input_bytes > index_limit) {
        throw std::length_error("input exceeds 32-bit symbol indices");
    }
    symbols_.reserve(input_bytes);
    heap_.reserve(input_bytes);
}

void Scratch::place(Index pos, Edge edge) noexcept {
    heap_[pos] = edge;
    symbols_[edge.left].heap_pos = pos;
}

void Scratch::sift_down(Index pos, Edge edge) noexcept {
    while (pos < heap_.size() / 2) {
        auto child = pos * 2 + 1;
        if (child + 1 < heap_.size() && heap_[child + 1] < heap_[child]) {
            ++child;
        }
        if (!(heap_[child] < edge)) {
            break;
        }
        place(pos, heap_[child]);
        pos = child;
    }
    place(pos, edge);
}

void Scratch::repair(Index pos, Edge edge) noexcept {
    if (pos != 0 && edge < heap_[(pos - 1) / 2]) {
        do {
            const auto parent = (pos - 1) / 2;
            place(pos, heap_[parent]);
            pos = parent;
        } while (pos != 0 && edge < heap_[(pos - 1) / 2]);
        place(pos, edge);
    } else {
        sift_down(pos, edge);
    }
}

void Scratch::erase(Index left) noexcept {
    const auto pos = symbols_[left].heap_pos;
    if (pos == none) {
        return;
    }
    symbols_[left].heap_pos = none;
    const auto last = heap_.back();
    heap_.pop_back();
    if (pos < heap_.size()) {
        repair(pos, last);
    }
}

void Scratch::set(Edge edge) {
    auto pos = symbols_[edge.left].heap_pos;
    if (pos == none) {
        pos = static_cast<Index>(heap_.size());
        heap_.push_back(edge);
    }
    repair(pos, edge);
}

void Tokenizer::encode(std::string_view input, std::vector<TokenId>& out, Scratch& scratch) const {
    constexpr auto none = Scratch::none;
    auto& symbols = scratch.symbols_;
    auto& heap = scratch.heap_;
    symbols.clear();
    heap.clear();
    out.clear();
    if (input.empty()) {
        return;
    }
    scratch.reserve(input.size());
    out.reserve(input.size());

    // Ordinary bytes always occupy a complete first row. Specials win before
    // any merges, and no merge rule can consume a special ID.
    const auto byte_base = trie_[ordinary_root].base;
    while (!input.empty()) {
        const auto byte = byte_of(input.front());
        auto id = special_starts_[byte] ? longest_special(input) : -1;
        if (id < 0) {
            id = trie_[byte_base + byte].terminal;
            input.remove_prefix(1);
        } else {
            const auto k = static_cast<Index>(id);
            input.remove_prefix(offsets_[k + 1] - offsets_[k]);
        }
        const auto i = static_cast<Index>(symbols.size());
        symbols.push_back({id, i == 0 ? none : i - 1, i + 1, none});
    }
    symbols.back().next = none;

    // Heapify all initial adjacent pairs in linear time.
    for (Index i = 0; i + 1 < symbols.size(); ++i) {
        if (const auto* rule = find_rule(symbols[i].id, symbols[i + 1].id)) {
            symbols[i].heap_pos = static_cast<Index>(heap.size());
            heap.push_back({rule->rank, i, rule->result});
        }
    }
    for (auto i = static_cast<Index>(heap.size() / 2); i > 0; --i) {
        scratch.sift_down(i - 1, heap[i - 1]);
    }

    const auto refresh = [&](Index i) {
        const auto next = symbols[i].next;
        if (next != none) {
            if (const auto* rule = find_rule(symbols[i].id, symbols[next].id)) {
                scratch.set({rule->rank, i, rule->result});
                return;
            }
        }
        scratch.erase(i);
    };
    while (!heap.empty()) {
        const auto best = heap.front();
        auto& left = symbols[best.left];
        const auto right = left.next;
        scratch.erase(right);
        left.id = best.result;
        left.next = symbols[right].next;
        if (left.next != none) {
            symbols[left.next].prev = best.left;
        }
        // The left index survives, preserving the original tie-break order.
        // Only the two pairs touching the new symbol can have changed.
        refresh(best.left);
        if (left.prev != none) {
            refresh(left.prev);
        }
    }
    for (Index i = 0; i != none; i = symbols[i].next) {
        out.push_back(symbols[i].id);
    }
}

void Tokenizer::decode_bytes(std::span<const TokenId> ids, std::string& out,
                             bool skip_special) const {
    out.clear();
    for (const auto id : ids) {
        if (!skip_special || !is_special(id)) {
            out.append(bytes(id));
        }
    }
}

std::string_view StreamDecoder::next_chunk(std::string_view& input) noexcept {
    if (used_ == 0) {
        const auto first = byte_of(input.front());
        if (first < 0x80) {
            std::size_t n = 1;
            while (n < input.size() && byte_of(input[n]) < 0x80) {
                ++n;
            }
            const auto run = input.substr(0, n);
            input.remove_prefix(n);
            return run;
        }
        pending_[0] = input.front();
        input.remove_prefix(1);
        if (first < 0xc2 || first > 0xf4) {
            return replacement;
        }
        used_ = 1;
    }

    const auto lead = byte_of(pending_[0]);
    const std::size_t width = lead < 0xe0 ? 2 : (lead < 0xf0 ? 3 : 4);
    while (!input.empty() && used_ < width) {
        const auto byte = byte_of(input.front());
        // Constrain byte two to exclude overlong forms, surrogate code
        // points and values above U+10FFFF. Reprocess the offending byte as
        // the next lead, replacing only the maximal valid prefix so far.
        if (byte < 0x80 || byte > 0xbf ||
            (used_ == 1 && ((lead == 0xe0 && byte < 0xa0) ||
                            (lead == 0xed && byte > 0x9f) ||
                            (lead == 0xf0 && byte < 0x90) ||
                            (lead == 0xf4 && byte > 0x8f)))) {
            reset();
            return replacement;
        }
        pending_[used_++] = input.front();
        input.remove_prefix(1);
    }
    if (used_ < width) {
        return {};
    }
    reset();
    return {pending_.data(), width};
}

} // namespace bpe
