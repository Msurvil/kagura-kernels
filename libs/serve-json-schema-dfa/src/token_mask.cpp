#include <serve_json/token_mask.hpp>

#include "internal.hpp"

#include <numeric>
#include <utility>

namespace serve_json::detail {

struct MaskData {
    // Compressed vocabulary trie in preorder. A failed edge skips the
    // contiguous subtree. Terminal ranges retain every duplicate token ID.
    struct Branch {
        std::size_t first, terminals, offset, length, depth, skip;
    };
    struct Entry {
        State key;
        std::uint64_t age{};
    };
    static constexpr std::size_t ways = 4;
    static constexpr std::size_t levels = 32;
    std::vector<std::string> vocab;
    std::vector<Index> ids;
    std::vector<Branch> trie;
    std::vector<State> scratch;
    std::vector<Entry> entries;
    std::vector<std::uint64_t> masks;
    std::uint64_t tick{};
    std::size_t words{};

    explicit MaskData(std::vector<std::string> tokens, std::size_t slots)
        : vocab(std::move(tokens)) {
        if (vocab.empty() || vocab.size() > 65536)
            throw std::invalid_argument("vocabulary size must be 1..65536");
        words = (vocab.size() + 63) / 64;
        if (slots > masks.max_size() / words) throw std::length_error("mask cache too large");
        entries.resize(slots);
        masks.resize(slots * words);
        ids.resize(vocab.size());
        std::iota(ids.begin(), ids.end(), Index{0});
        std::sort(ids.begin(), ids.end(), [&](Index a, Index b) { return vocab[a] < vocab[b]; });
        trie.reserve(2 * ids.size());
        build(0, ids.size(), 0, 0, 0);
        scratch.resize(levels + 2);
    }

    std::string_view word(std::size_t pos) const { return vocab[ids[pos]]; }

    void build(std::size_t first, std::size_t end, std::size_t offset,
               std::size_t length, std::size_t depth) {
        std::size_t at = trie.size(), pos = first;
        std::size_t used = offset + length;
        while (pos < end && word(pos).size() == used) ++pos;
        trie.push_back({first, pos, offset, length, depth, 0});
        while (pos < end) {
            std::size_t stop = pos + 1;
            if (depth == levels) {
                // Bound scratch space even for a vocabulary of successively
                // longer prefixes. Check remaining suffixes independently.
                trie.push_back({pos, stop, used, word(pos).size() - used, depth + 1, trie.size() + 1});
            } else {
                auto a = word(pos);
                while (stop < end && word(stop)[used] == a[used]) ++stop;
                auto b = word(stop - 1);
                std::size_t common = used + 1;
                while (common < std::min(a.size(), b.size()) && a[common] == b[common]) ++common;
                build(pos, stop, used, common - used, depth + 1);
            }
            pos = stop;
        }
        trie[at].skip = trie.size();
    }

    static void snapshot(State& dst, const State& src) noexcept {
        dst.owner_ = src.owner_;
        dst.cursor_ = src.cursor_;
        dst.depth_ = src.depth_;
        std::copy_n(src.frames_.begin(), src.depth_, dst.frames_.begin());
    }

    static bool same(const State& a, const State& b) noexcept {
        return a.owner_ == b.owner_ && a.depth_ == b.depth_ && a.cursor_ == b.cursor_ &&
               std::equal(a.frames_.begin(), a.frames_.begin() + a.depth_, b.frames_.begin());
    }

    // Hash selected fields for placement only. Equality always checks every
    // active field, even for deliberately colliding states.
    static std::uint64_t hash(const State& state) noexcept {
        const auto& c = state.cursor_;
        std::uint64_t h = static_cast<unsigned>(c.phase);
        auto mix = [&](std::uint64_t v) {
            h = (h ^ v) * 0x9e3779b97f4a7c15ULL;
            h ^= h >> 32;
        };
        mix(c.node);
        mix(c.row);
        if (c.phase == Phase::number) {
            mix(c.number.phase);
            mix(c.number.trailing);
            mix(c.number.last_fraction);
            mix(c.number.magnitude);
        }
        if (c.decoder.mode != Decoder::plain) {
            mix(c.decoder.mode);
            mix(c.decoder.part);
            mix(c.decoder.base);
        }
        for (unsigned i = 0; i < state.depth_; ++i) {
            const auto& f = state.frames_[i];
            mix(f.node * 2u + f.object);
            if (f.object) for (auto w : f.seen.words) mix(w);
        }
        return h;
    }

    void traverse(const Program& p, const State& state, std::uint64_t* bits) noexcept {
        std::fill_n(bits, words, 0);
        snapshot(scratch[0], state);
        for (std::size_t i = 0; i < trie.size();) {
            const auto& edge = trie[i];
            if (edge.depth) {
                State& next = scratch[edge.depth];
                snapshot(next, scratch[edge.depth - 1]);
                auto bytes = word(edge.first).substr(edge.offset, edge.length);
                if (!Runner{p, next}.consume(bytes)) {
                    i = edge.skip;
                    continue;
                }
            }
            for (std::size_t j = edge.first; j < edge.terminals; ++j) {
                Index id = ids[j];
                bits[id / 64] |= std::uint64_t{1} << (id % 64);
            }
            ++i;
        }
    }

    void compute(const Program& p, const State& state, std::span<std::uint64_t> out) {
        if (out.size() < words || state.owner_ != p.id)
            throw std::invalid_argument("short token mask or foreign state");
        std::fill(out.begin() + words, out.end(), 0);
        if (entries.empty()) return traverse(p, state, out.data());
        std::size_t first = (hash(state) % ((entries.size() + ways - 1) / ways)) * ways;
        std::size_t slot = first;
        for (std::size_t i = first; i < std::min(first + ways, entries.size()); ++i) {
            if (same(entries[i].key, state)) {
                entries[i].age = ++tick;
                std::copy_n(masks.data() + i * words, words, out.data());
                return;
            }
            if (entries[i].age < entries[slot].age) slot = i;
        }
        traverse(p, state, out.data());
        snapshot(entries[slot].key, state);
        entries[slot].age = ++tick;
        std::copy_n(out.data(), words, masks.data() + slot * words);
    }
};

} // namespace serve_json::detail

namespace serve_json {

TokenMaskEngine::TokenMaskEngine(Dfa dfa, std::vector<std::string> vocabulary, std::size_t cache_entries)
    : dfa_(std::move(dfa)),
      data_(std::make_unique<detail::MaskData>(std::move(vocabulary), cache_entries)) {}
TokenMaskEngine::~TokenMaskEngine() = default;
TokenMaskEngine::TokenMaskEngine(TokenMaskEngine&&) noexcept = default;
TokenMaskEngine& TokenMaskEngine::operator=(TokenMaskEngine&&) noexcept = default;

std::size_t TokenMaskEngine::vocab_size() const noexcept { return data_->vocab.size(); }
std::size_t TokenMaskEngine::mask_words() const noexcept { return data_->words; }
void TokenMaskEngine::compute_mask(const State& state, std::span<std::uint64_t> out) {
    data_->compute(*dfa_.program_, state, out);
}
bool TokenMaskEngine::advance_token(State& state, std::size_t id) const noexcept {
    return id < vocab_size() && dfa_.advance(state, data_->vocab[id]);
}

} // namespace serve_json
