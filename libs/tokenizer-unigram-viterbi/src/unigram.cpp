// SPDX-License-Identifier: MIT
#include <unigram/unigram.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace unigram {
namespace {

constexpr std::string_view hex = "0123456789ABCDEF";
constexpr auto none = std::numeric_limits<std::size_t>::max();
constexpr double negative_inf = -std::numeric_limits<double>::infinity();

std::size_t parse_byte(std::string_view text) {
    if (text.size() != 6 || !text.starts_with("<0x") || text.back() != '>') {
        return none;
    }
    const auto high = hex.find(text[3]);
    const auto low = hex.find(text[4]);
    return high == none || low == none ? none : high * 16 + low;
}

}  // namespace

PieceTrie::PieceTrie(std::vector<Piece> vocabulary, float byte_score)
    : pieces_(std::move(vocabulary)) {
    if (!std::isfinite(byte_score)) {
        throw std::invalid_argument("byte score must be finite");
    }
    if (pieces_.size() > missing) {
        throw std::length_error("too many pieces");
    }
    bytes_.fill(missing);
    std::vector<TokenId> sorted;
    sorted.reserve(pieces_.size());
    for (TokenId id = 0; id < pieces_.size(); ++id) {
        const auto& [text, score] = pieces_[id];
        if (text.empty() || !std::isfinite(score)) {
            throw std::invalid_argument("pieces require nonempty text and finite scores");
        }
        const auto byte = parse_byte(text);
        if (byte != none) {
            if (bytes_[byte] != missing) {
                throw std::invalid_argument("duplicate byte piece");
            }
            bytes_[byte] = id;
        } else {
            sorted.push_back(id);
            max_length_ = std::max(max_length_, text.size());
        }
    }
    for (std::size_t b = 0; b < bytes_.size(); ++b) {
        if (bytes_[b] == missing) {
            if (pieces_.size() == missing) {
                throw std::length_error("too many pieces for byte fallback");
            }
            bytes_[b] = static_cast<TokenId>(pieces_.size());
            std::string label = "<0x00>";
            label[3] = hex[b / 16];
            label[4] = hex[b % 16];
            pieces_.push_back({std::move(label), byte_score});
        }
    }

    // Each range shares a prefix. Emit all its children together before descending.
    std::sort(sorted.begin(), sorted.end(), [&](TokenId a, TokenId b) {
        return pieces_[a].text < pieces_[b].text;
    });
    struct Range {
        std::uint32_t node;
        std::size_t begin, end, depth;
    };
    nodes_.emplace_back();
    labels_.push_back(0);
    std::vector<Range> pending{{0, 0, sorted.size(), 0}};
    while (!pending.empty()) {
        auto [node, begin, end, depth] = pending.back();
        pending.pop_back();
        if (begin < end && pieces_[sorted[begin]].text.size() == depth) {
            nodes_[node].terminal = sorted[begin++];
            if (begin < end && pieces_[sorted[begin]].text.size() == depth) {
                throw std::invalid_argument("duplicate piece");
            }
        }
        nodes_[node].first_child = static_cast<std::uint32_t>(nodes_.size());
        while (begin < end) {
            const auto label = pieces_[sorted[begin]].text[depth];
            const auto first = begin++;
            while (begin < end && pieces_[sorted[begin]].text[depth] == label) {
                ++begin;
            }
            if (nodes_.size() == missing) {
                throw std::length_error("trie too large");
            }
            const auto index = static_cast<std::uint32_t>(nodes_.size());
            const auto byte = static_cast<unsigned char>(label);
            if (node == 0) {
                roots_[byte] = index;
            }
            ++nodes_[node].count;
            labels_.push_back(byte);
            nodes_.emplace_back();
            pending.push_back({index, first, begin, depth + 1});
        }
    }
}

std::uint32_t PieceTrie::child(const Node& parent, unsigned char label) const noexcept {
    if (parent.count == 0) {
        return 0;
    }
    const auto* begin = labels_.data() + parent.first_child;
    const auto* end = begin + parent.count;
    const auto* found = parent.count <= 6 ? std::find(begin, end, label)
                                          : std::lower_bound(begin, end, label);
    return found != end && *found == label ? static_cast<std::uint32_t>(found - labels_.data()) : 0;
}

std::string PieceTrie::decode(std::span<const TokenId> ids) const {
    std::string result;
    result.reserve(ids.size());
    for (const auto id : ids) {
        const auto& text = piece(id).text;
        if (const auto byte = parse_byte(text); byte != none) {
            result.push_back(static_cast<char>(byte));
        } else {
            result.append(text);
        }
    }
    return result;
}

ViterbiScratch::ViterbiScratch(std::size_t max_bytes) {
    reserve(max_bytes);
}

void ViterbiScratch::reserve(std::size_t max_bytes) {
    if (max_bytes <= capacity()) {
        return;
    }
    if (max_bytes >= cells_.max_size()) {
        throw std::length_error("scratch too large");
    }
    cells_.resize(max_bytes + 1);
    tokens_.resize(max_bytes);
}

std::span<const TokenId> encode_viterbi(const PieceTrie& trie, std::string_view input,
                                         ViterbiScratch& scratch) {
    const auto size = input.size();
    if (size == 0) {
        return {};
    }
    if (size > scratch.capacity()) {
        throw std::length_error("reserve scratch for the input byte count");
    }
    auto* dp = scratch.cells_.data();
    dp[0].score = 0;
    for (std::size_t i = 1; i <= size; ++i) {
        dp[i].score = negative_inf;
    }
    for (std::size_t i = 0; i < size; ++i) {
        const double prefix = dp[i].score;
        trie.for_each_match(input, i, [&](Match match) {
            auto& dest = dp[i + match.length];
            const double score = prefix + match.score;
            // Earlier starts arrive first, so strict improvement keeps the longer last piece.
            if (score > dest.score) {
                dest = {score, match.id, static_cast<std::uint32_t>(match.length)};
            }
        });
    }
    auto* end = scratch.tokens_.data() + size;
    auto* begin = end;
    for (auto pos = size; pos != 0; pos -= dp[pos].length) {
        *--begin = dp[pos].id;
    }
    return {begin, end};
}

namespace {

struct Hypothesis {
    double score;
    std::size_t prefix_rank;
    TokenId id;
    std::uint32_t length;
};

bool better(const Hypothesis& a, const Hypothesis& b) {
    if (a.score != b.score) {
        return a.score > b.score;
    }
    if (a.length != b.length) {
        return a.length > b.length;
    }
    return a.prefix_rank < b.prefix_rank;
}

using Rankings = std::vector<std::vector<Hypothesis>>;

Rankings rank_paths(const PieceTrie& trie, std::string_view input, std::size_t n) {
    Rankings paths(input.size() + 1);
    paths[0].push_back({0, 0, 0, 0});
    for (std::size_t i = 0; i < input.size(); ++i) {
        auto& prefixes = paths[i];
        // All incoming edges have arrived. Freeze ranks before storing backpointers.
        std::sort_heap(prefixes.begin(), prefixes.end(), better);
        trie.for_each_match(input, i, [&](Match match) {
            auto& dest = paths[i + match.length];
            for (std::size_t rank = 0; rank < prefixes.size(); ++rank) {
                const Hypothesis path{prefixes[rank].score + match.score, rank, match.id,
                                      static_cast<std::uint32_t>(match.length)};
                if (dest.size() == n) {
                    if (!better(path, dest.front())) {
                        break;  // Later prefixes through this same edge cannot improve the heap.
                    }
                    std::pop_heap(dest.begin(), dest.end(), better);
                    dest.pop_back();
                }
                dest.push_back(path);
                std::push_heap(dest.begin(), dest.end(), better);
            }
        });
    }
    auto& final = paths.back();
    std::sort_heap(final.begin(), final.end(), better);
    return paths;
}

std::vector<TokenId> trace(const Rankings& paths, std::size_t rank) {
    std::vector<TokenId> ids;
    std::size_t pos = paths.size() - 1;
    while (pos != 0) {
        const auto& path = paths[pos][rank];
        ids.push_back(path.id);
        rank = path.prefix_rank;
        pos -= path.length;
    }
    std::reverse(ids.begin(), ids.end());
    return ids;
}

// Exactly 53 random bits in [0, 1), independent of standard library distributions.
double uniform(std::mt19937_64& rng) {
    return static_cast<double>(rng() >> 11) * 0x1.0p-53;
}

std::vector<TokenId> sample_lattice(const PieceTrie& trie, std::string_view input,
                                    std::mt19937_64& rng, double alpha) {
    struct Prefix {
        std::size_t head = none;
        double best = negative_inf;
        double log_mass = 0;
        double total = 0;
    };
    struct Edge {
        std::size_t next;
        std::uint32_t length;
        TokenId id;
        double weight;
    };
    std::vector<Prefix> prefixes(input.size() + 1);
    std::vector<Edge> edges;
    edges.reserve(input.size());
    prefixes[0].best = 0;

    // log_mass[i] = log sum_path exp(alpha * (score(path) - best[i])).
    // Subtract the best score before scaling, so even enormous alpha stays usable.
    for (std::size_t i = 0; i <= input.size(); ++i) {
        auto& here = prefixes[i];
        if (i != 0) {
            double maximum = negative_inf;
            for (auto e = here.head; e != none; e = edges[e].next) {
                auto& edge = edges[e];
                edge.weight = prefixes[i - edge.length].log_mass + alpha * (edge.weight - here.best);
                maximum = std::max(maximum, edge.weight);
            }
            for (auto e = here.head; e != none; e = edges[e].next) {
                auto& weight = edges[e].weight;
                weight = std::exp(weight - maximum);
                here.total += weight;
            }
            here.log_mass = maximum + std::log(here.total);
        }
        trie.for_each_match(input, i, [&](Match match) {
            auto& dest = prefixes[i + match.length];
            const double score = here.best + match.score;
            dest.best = std::max(dest.best, score);
            edges.push_back({dest.head, static_cast<std::uint32_t>(match.length), match.id, score});
            dest.head = edges.size() - 1;
        });
    }

    std::vector<TokenId> ids;
    for (auto pos = input.size(); pos != 0;) {
        const auto& here = prefixes[pos];
        double draw = uniform(rng) * here.total;
        auto e = here.head;
        while (edges[e].next != none && draw >= edges[e].weight) {
            draw -= edges[e].weight;
            e = edges[e].next;
        }
        ids.push_back(edges[e].id);
        pos -= edges[e].length;
    }
    std::reverse(ids.begin(), ids.end());
    return ids;
}

}  // namespace

std::vector<Segmentation> encode_nbest(const PieceTrie& trie, std::string_view input,
                                       std::size_t n) {
    if (n == 0) {
        return {};
    }
    const auto paths = rank_paths(trie, input, n);
    std::vector<Segmentation> result;
    result.reserve(paths.back().size());
    for (std::size_t rank = 0; rank < paths.back().size(); ++rank) {
        result.push_back({trace(paths, rank), paths.back()[rank].score});
    }
    return result;
}

std::vector<TokenId> encode_sample(const PieceTrie& trie, std::string_view input,
                                   std::mt19937_64& rng, double alpha, std::size_t nbest) {
    if (!(alpha >= 0.0)) {
        throw std::invalid_argument("alpha must be nonnegative");
    }
    if (nbest == 1 || std::isinf(alpha)) {
        ViterbiScratch scratch(input.size());
        const auto ids = encode_viterbi(trie, input, scratch);
        return {ids.begin(), ids.end()};
    }
    if (nbest == 0) {
        return sample_lattice(trie, input, rng, alpha);
    }
    const auto paths = rank_paths(trie, input, nbest);
    const auto& final = paths.back();
    const auto weight = [&](const Hypothesis& path) {
        return std::exp(alpha * (path.score - final.front().score));
    };
    double total = 0;
    for (const auto& path : final) {
        total += weight(path);
    }
    double draw = uniform(rng) * total;
    std::size_t rank = 0;
    while (rank + 1 < final.size()) {
        draw -= weight(final[rank]);
        if (draw < 0) {
            break;
        }
        ++rank;
    }
    return trace(paths, rank);
}

}  // namespace unigram
