#include "trace_dedup/dedup.hpp"
#include "components.hpp"
#include "tokens.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace trace_dedup {
namespace {

using Index = std::size_t;
using Corpus = std::span<const Trace>;
constexpr Index absent = std::numeric_limits<Index>::max();

bool preferred(const Trace& a, const Trace& b) noexcept {
    return a.score != b.score ? a.score > b.score : a.id < b.id;
}

void validate(Corpus traces) {
    std::vector<std::string_view> ids;
    ids.reserve(traces.size());
    for (const auto& trace : traces) {
        if (trace.id.empty()) throw std::invalid_argument("empty trace id");
        if (!std::isfinite(trace.score)) throw std::invalid_argument("non-finite trace score");
        ids.push_back(trace.id);
    }
    std::sort(ids.begin(), ids.end());
    if (std::adjacent_find(ids.begin(), ids.end()) != ids.end()) {
        throw std::invalid_argument("duplicate trace id");
    }
}

struct Canonical {
    Index index;
    std::string text;
    std::uint64_t hash;
    Digest digest{};
};

struct Document {
    Index index;
    std::vector<Shingle> keys;
    Index required;
};

// Find the least m satisfying m / size >= threshold. Use the same floating
// comparison as Jaccard so inclusive boundaries agree even after rounding.
Index minimum_overlap(Index size, double threshold) noexcept {
    Index low = 0, high = size;
    while (low < high) {
        const auto mid = low + (high - low) / 2;
        if (static_cast<double>(mid) / static_cast<double>(size) < threshold) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    return low;
}

std::vector<Document> collapse(Corpus traces, const Config& config, Detection& result) {
    std::vector<Canonical> records;
    records.reserve(traces.size());
    for (Index i = 0; i < traces.size(); ++i) {
        auto text = normalize(traces[i].text, config.comments);
        const auto hash = hash64(text);
        records.push_back({i, std::move(text), hash});
    }
    std::sort(records.begin(), records.end(), [](const auto& a, const auto& b) {
        return a.hash < b.hash;
    });

    std::vector<Document> docs;
    docs.reserve(traces.size());
    std::vector<Shingle> scratch;
    result.exact_of.resize(traces.size());
    for (auto first = records.begin(); first != records.end();) {
        auto end = first + 1;
        while (end != records.end() && end->hash == first->hash) ++end;
        if (end - first > 1) {
            for (auto it = first; it != end; ++it) it->digest = sha256(it->text);
            std::sort(first, end, [&](const auto& a, const auto& b) {
                if (a.digest != b.digest) return a.digest < b.digest;
                if (a.text != b.text) return a.text < b.text;
                return preferred(traces[a.index], traces[b.index]);
            });
        }
        while (first != end) {
            const auto rep = first->index;
            auto it = first;
            do {
                result.exact_of[it->index] = rep;
                ++it;
            } while (it != end && it->digest == first->digest && it->text == first->text);

            scratch.resize(first->text.size());
            const auto keys = shingles_into(first->text, scratch, config.shingling);
            docs.push_back({rep, {keys.begin(), keys.end()}, minimum_overlap(keys.size(), config.threshold)});
            first = it;
        }
    }
    result.stats.exact_duplicates = traces.size() - docs.size();
    std::sort(docs.begin(), docs.end(), [&](const auto& a, const auto& b) {
        if (a.keys.size() != b.keys.size()) return a.keys.size() < b.keys.size();
        return traces[a.index].id < traces[b.index].id;
    });
    return docs;
}

// Packed posting lists. Inserting by ascending set size lets a probe stop as
// soon as a prior document is too short, even in a bucket with key collisions.
class PostingIndex {
    struct Entry {
        std::uint64_t key;
        Index doc;
        Index next;
    };
    std::vector<Index> heads_;
    std::vector<Entry> entries_;

public:
    explicit PostingIndex(Index count) : heads_(std::max(Index{1}, count), absent) {
        entries_.reserve(count);
    }

    template<class Visit>
    void probe_and_add(std::uint64_t key, Index doc, Index lower, Visit visit) {
        auto& head = heads_[key % heads_.size()];
        for (Index i = head; i != absent; i = entries_[i].next) {
            const auto& entry = entries_[i];
            if (entry.doc < lower) break;
            if (entry.key == key && entry.doc != doc) visit(entry.doc);
        }
        entries_.push_back({key, doc, head});
        head = entries_.size() - 1;
    }
};

Index prefix_size(const Document& doc) noexcept {
    return doc.keys.empty() ? 0 : doc.keys.size() - doc.required + 1;
}

// Shared boilerplate is a poor index key. Rank rarer shingles first using a
// bounded histogram. Bucket collisions affect cost only, since the full key
// breaks ties and every document uses the same total order.
class PrefixOrder {
    std::vector<std::uint32_t> frequency_;
    std::vector<Shingle> scratch_;

    Index bucket(Shingle key) const noexcept {
        return static_cast<Index>(key) & (frequency_.size() - 1);
    }

public:
    PrefixOrder(const std::vector<Document>& docs, Index prefixes)
        : frequency_(std::bit_ceil(std::clamp(prefixes, Index{64}, Index{1} << 20))) {
        for (const auto& doc : docs) {
            for (auto key : doc.keys) {
                auto& count = frequency_[bucket(key)];
                if (count != std::numeric_limits<std::uint32_t>::max()) ++count;
            }
        }
        scratch_.reserve(docs.back().keys.size());
    }

    std::span<const Shingle> select(const Document& doc) {
        const auto length = prefix_size(doc);
        if (length == doc.keys.size()) return doc.keys;
        scratch_.assign(doc.keys.begin(), doc.keys.end());
        auto end = scratch_.begin() + static_cast<std::ptrdiff_t>(length);
        std::nth_element(scratch_.begin(), end, scratch_.end(), [&](Shingle a, Shingle b) {
            const auto x = frequency_[bucket(a)];
            const auto y = frequency_[bucket(b)];
            return x != y ? x < y : a < b;
        });
        std::sort(scratch_.begin(), end);
        return {scratch_.data(), length};
    }
};

std::uint64_t band_key(const Signature& sig, Index start, Index rows) noexcept {
    auto value = detail::mix(start + 1);
    for (Index i = start; i < start + rows; ++i) value = detail::mix(value ^ sig[i]);
    return value;
}

void link_pairs(const std::vector<Document>& docs, const Config& config, const MinHasher& hasher,
                detail::Components& clusters, Statistics& stats, const MatchObserver& observe) {
    if (docs.size() < 2) return;
    if (docs.size() > absent / config.bands) throw std::length_error("LSH index too large");
    Index prefixes = 0;
    for (const auto& doc : docs) {
        if (prefix_size(doc) > absent - prefixes) throw std::length_error("prefix index too large");
        prefixes += prefix_size(doc);
    }
    PostingIndex lsh(docs.size() * config.bands);
    PostingIndex prefix(prefixes);
    PrefixOrder order(docs, prefixes);
    std::vector<Index> seen(docs.size(), absent);
    Index lower = 0;
    for (Index i = 0; i < docs.size(); ++i) {
        const auto& doc = docs[i];
        if (doc.keys.empty()) continue; // All empty traces collapsed together.
        while (docs[lower].keys.size() < doc.required) ++lower;

        auto verify = [&](Index j, Source source) {
            if (seen[j] == i) return;
            seen[j] = i;
            const auto& other = docs[j];
            const bool from_lsh = source == Source::lsh;
            ++(from_lsh ? stats.lsh_candidates : stats.prefix_candidates);
            const auto score = jaccard(doc.keys, other.keys);
            if (score < config.threshold) return;
            ++(from_lsh ? stats.lsh_matches : stats.prefix_matches);
            clusters.join(doc.index, other.index);
            if (observe) observe({other.index, doc.index, score, source});
        };

        const auto signature = hasher.signature(doc.keys);
        const auto start = std::chrono::steady_clock::now();
        for (Index offset = 0; offset < num_hashes; offset += config.rows) {
            lsh.probe_and_add(band_key(signature, offset, config.rows), i, lower,
                              [&](Index j) { verify(j, Source::lsh); });
        }
        stats.lsh_time += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start);

        // A qualifying pair has at least 'required' shared keys on each side.
        // Its first shared key must therefore occur in both indexed prefixes.
        for (auto key : order.select(doc)) {
            prefix.probe_and_add(key, i, lower, [&](Index j) { verify(j, Source::prefix); });
        }
    }
}

} // namespace

Deduplicator::Deduplicator(Config config) : config_(config), hasher_(config.seed) {
    if (config.bands == 0 || config.bands > num_hashes || num_hashes % config.bands != 0 ||
        config.rows != num_hashes / config.bands) {
        throw std::invalid_argument("bands times rows must equal 128");
    }
    if (!(config.threshold > 0 && config.threshold <= 1)) {
        throw std::invalid_argument("threshold must be in (0, 1]");
    }
    if (config.shingling.k == 0 ||
        (config.shingling.unit != Unit::token && config.shingling.unit != Unit::byte)) {
        throw std::invalid_argument("invalid shingling options");
    }
    if (config.comments != Comments::mixed && config.comments != Comments::slash &&
        config.comments != Comments::hash && config.comments != Comments::none) {
        throw std::invalid_argument("unknown comment style");
    }
}

Detection Deduplicator::detect(Corpus traces, const MatchObserver& observe) const {
    validate(traces);
    Detection result;
    const auto docs = collapse(traces, config_, result);
    detail::Components clusters(traces.size());
    link_pairs(docs, config_, hasher_, clusters, result.stats, observe);
    std::vector<Index> winners(traces.size(), absent);
    for (const auto& doc : docs) {
        auto& winner = winners[clusters.find(doc.index)];
        if (winner == absent) ++result.stats.clusters;
        if (winner == absent || preferred(traces[doc.index], traces[winner])) winner = doc.index;
    }
    result.cluster_of.reserve(traces.size());
    for (auto rep : result.exact_of) result.cluster_of.push_back(winners[clusters.find(rep)]);
    return result;
}

} // namespace trace_dedup
