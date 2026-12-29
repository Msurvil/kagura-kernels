#include "traj/dedup.hpp"
#include "bytes.hpp"

#include <algorithm>
#include <bit>
#include <limits>

namespace traj {
namespace {
using detail::load;
using Word = std::uint64_t;
constexpr Word prime = 0x9e3779b185ebca87ULL;

Word mix(Word x) {
    x ^= x >> 31;
    x *= 0xd6e8feb86659fd93ULL;
    x ^= x >> 29;
    x *= 0xa24baed4963ee407ULL;
    return x ^ (x >> 32);
}

Word tail(const char* p, std::size_t n) {
    if (n >= 4)
        return load<std::uint32_t>(p) | (Word(load<std::uint32_t>(p + n - 4)) << 32);
    if (!n) return 0;
    auto u = reinterpret_cast<const unsigned char*>(p);
    return Word(u[0]) | (Word(u[n / 2]) << 8) | (Word(u[n - 1]) << 16);
}

// Each word holds one bit of all 64 vote counters. Carry propagation
// usually ends after a few planes, independent of the number of features.
struct Sketch {
    std::array<Word, 64> planes{};
    std::size_t count{};
    Word previous{};
    std::array<std::uint32_t, 64> bins;
    static constexpr auto empty = std::numeric_limits<std::uint32_t>::max();

    Sketch() { bins.fill(empty); }

    void vote(Word bits) {
        ++count;
        for (std::size_t i = 0; bits; ++i) {
            Word carry = planes[i] & bits;
            planes[i] ^= bits;
            bits = carry;
        }
    }

    void feature(const char* p, std::size_t n, const char* end, Word seed) {
        Word h = seed ^ (n * prime);
        if (n < 8 && end - p >= 8) {
            h ^= load<Word>(p) & ((Word{1} << (8 * n)) - 1);
        } else if (n <= 16 && n >= 8) {
            h ^= load<Word>(p) + std::rotl(load<Word>(p + n - 8), 27);
        } else if (n >= 8) {
            h ^= content_hash({p, n});
        } else {
            Word w = 0;
            for (std::size_t i = 0; i < n; ++i)
                w |= Word(static_cast<unsigned char>(p[i])) << (8 * i);
            h ^= w;
        }
        h = mix(h);
        auto& bin = bins[h >> 58];
        // One-permutation MinHash, reserving all ones for an empty bin.
        bin = std::min(bin, static_cast<std::uint32_t>(h) >> 1);
        // Bigrams keep a repeated keyword from dominating every SimHash vote.
        vote(mix(h ^ std::rotl(previous, 17)));
        previous = h;
    }

    void token(const char* p, std::size_t n, const char* end, Word seed) {
        // A long unbroken log or source line must contribute more than one vote.
        while (n > 32) {
            feature(p, 32, end, seed);
            p += 32;
            n -= 32;
        }
        feature(p, n, end, seed);
    }

    void turn(TurnView t) {
        Word seed = (1 + static_cast<Word>(t.role)) * 0x7c4a7f29af9dc75bULL;
        previous = seed;
        const char* p = t.content.data();
        const char* start = p;
        const char* end = p + t.content.size();
        // One high bit per ASCII whitespace/control byte, without borrowing
        // across lanes. UTF-8 continuation and lead bytes never split a token.
        constexpr Word ones = 0x0101010101010101ULL;
        while (end - p >= 8) {
            Word x = load<Word>(p);
            Word mask = ~(((x & (127 * ones)) + 95 * ones) | x) & (128 * ones);
            while (mask) {
                auto split = p + std::countr_zero(mask) / 8;
                if (start != split) token(start, split - start, end, seed);
                start = split + 1;
                mask &= mask - 1;
            }
            p += 8;
        }
        for (; p != end; ++p) {
            if (static_cast<unsigned char>(*p) <= 32) {
                if (p != start) token(start, p - start, end, seed);
                start = p + 1;
            }
        }
        if (start != end) token(start, end - start, end, seed);
    }

    Fingerprint finish(Word hash) {
        Word majority = 0;
        for (std::size_t k = 0; (count >> k) != 0; ++k) {
            if ((count / 2) & (Word{1} << k)) majority &= planes[k];
            else majority |= planes[k];
        }
        return {hash, majority, bins};
    }
};

// Four disjoint 16-bit SimHash bands, then sixteen four-row MinHash bands.
std::array<std::uint32_t, 20> band_keys(const Fingerprint& fp) {
    std::array<std::uint32_t, 20> keys;
    for (unsigned i = 0; i < 4; ++i)
        keys[i] = static_cast<std::uint16_t>(fp.simhash >> (16 * i)) * 0x9e3779b1U;
    // Densify only for candidate retrieval, cycling to the next occupied bin.
    auto bins = fp.minhash;
    auto next = Sketch::empty;
    for (auto bin : bins) if (bin != Sketch::empty) { next = bin; break; }
    for (auto it = bins.rbegin(); it != bins.rend(); ++it) {
        if (*it == Sketch::empty) *it = next;
        else next = *it;
    }
    for (unsigned i = 0; i < 16; ++i) {
        auto p = bins.data() + i * 4;
        auto a = Word(p[0]) | (Word(p[1]) << 32);
        auto b = Word(p[2]) | (Word(p[3]) << 32);
        keys[4 + i] = static_cast<std::uint32_t>(mix(a ^ std::rotl(b, 23)));
    }
    return keys;
}
} // namespace

Word content_hash(std::string_view bytes) {
    auto p = bytes.data();
    auto n = bytes.size();
    Word result = n * prime;
    if (n >= 32) {
        Word a = 1, b = 2, c = 3, d = 4;
        do {
            a = std::rotl(a ^ load<Word>(p), 27) * prime;
            b = std::rotl(b ^ load<Word>(p + 8), 27) * prime;
            c = std::rotl(c ^ load<Word>(p + 16), 27) * prime;
            d = std::rotl(d ^ load<Word>(p + 24), 27) * prime;
            p += 32;
            n -= 32;
        } while (n >= 32);
        result ^= mix(a + std::rotl(b, 13)) ^ mix(c + std::rotl(d, 31));
    }
    while (n >= 8) {
        result = std::rotl(result ^ load<Word>(p), 27) * prime;
        p += 8;
        n -= 8;
    }
    return mix(result ^ tail(p, n));
}

Fingerprint fingerprint(std::string_view encoded) {
    Sketch sketch;
    auto hash = content_hash(encoded);
    while (!encoded.empty()) sketch.turn(detail::next_turn(encoded));
    return sketch.finish(hash);
}

double jaccard(const Fingerprint& a, const Fingerprint& b) {
    // Exclude jointly empty bins. Counting a copied minimum more than once
    // would inflate the influence of individual tokens in sparse sessions.
    unsigned same = 0, empty = 0;
    for (unsigned i = 0; i < 64; ++i) {
        same += a.minhash[i] == b.minhash[i];
        empty += (a.minhash[i] & b.minhash[i]) == Sketch::empty;
    }
    return empty == 64 ? 1.0 : static_cast<double>(same - empty) / (64 - empty);
}

Deduplicator::Deduplicator(DedupConfig config) : config_(config) {
    if (config.hamming > 64 || !(config.jaccard >= 0 && config.jaccard <= 1) ||
        config.window > 0xfffff)
        throw std::invalid_argument("invalid deduplication settings");
    if (!config.window) return;
    auto buckets = std::bit_ceil(config.window);
    mask_ = buckets - 1;
    history_.reserve(config.window);
    table_.resize(buckets * bands);
    roots_.resize(buckets * 2);
    nodes_.resize(config.window);
    free_.reserve(config.window);
    for (Link i = 0; i < config.window; ++i) free_.push_back(i);
}

// A link is zero, a one-based history slot, or a tagged branch index.
// Branch bits strictly decrease, bounding each walk by 64 even if all
// hashes land in a single bucket. Deletion recycles the collapsed branch.
Deduplicator::Link Deduplicator::find(Word hash) const {
    auto link = roots_[hash & (roots_.size() - 1)];
    while (link & branch) {
        const auto& node = nodes_[link ^ branch];
        link = node.children[(hash >> node.bit) & 1];
    }
    return link;
}

void Deduplicator::erase(Word hash) {
    auto* link = &roots_[hash & (roots_.size() - 1)];
    while (*link & branch) {
        auto& node = nodes_[*link ^ branch];
        auto side = (hash >> node.bit) & 1;
        if (!(node.children[side] & branch)) {
            free_.push_back(*link ^ branch);
            *link = node.children[1 - side];
            return;
        }
        link = &node.children[side];
    }
    *link = 0;
}

void Deduplicator::insert(Word hash, Link slot) {
    auto* link = &roots_[hash & (roots_.size() - 1)];
    if (!*link) {
        *link = slot;
        return;
    }
    auto other = history_[find(hash) - 1].hash;
    unsigned split = 63u - std::countl_zero(hash ^ other);
    while (*link & branch) {
        auto& node = nodes_[*link ^ branch];
        if (node.bit < split) break;
        link = &node.children[(hash >> node.bit) & 1];
    }
    auto index = free_.back();
    free_.pop_back();
    auto side = (hash >> split) & 1;
    auto& node = nodes_[index];
    node.bit = split;
    node.children[side] = slot;
    node.children[1 - side] = *link;
    *link = branch | index;
}

Match Deduplicator::check_and_insert(const Fingerprint& fp) {
    if (!config_.window) return Match::distinct;
    auto direct = find(fp.hash);
    if (direct && history_[direct - 1].hash == fp.hash) return Match::exact;
    if (!history_.empty() && (config_.jaccard == 0 || config_.hamming == 64)) return Match::near;
    const auto keys = band_keys(fp);
    std::array<Bucket*, bands> buckets;
    constexpr std::uint32_t tag = 0xfff00000U;
    for (std::size_t i = 0; i < bands; ++i) {
        auto& bucket = table_[i * (mask_ + 1) + (keys[i] & mask_)];
        buckets[i] = &bucket;
        for (auto slot : bucket.slots) {
            if (!slot || ((keys[i] ^ slot) & tag)) continue;
            // Reused ring slots always refer to a live fingerprint. A stale
            // tag can add one candidate, but never bypass full comparison.
            const auto& other = history_[(slot & ~tag) - 1];
            if (static_cast<unsigned>(std::popcount(fp.simhash ^ other.simhash)) <= config_.hamming ||
                jaccard(fp, other) >= config_.jaccard) return Match::near;
        }
    }
    if (cursor_ == history_.size()) history_.push_back(fp);
    else {
        erase(history_[cursor_].hash);
        history_[cursor_] = fp;
    }
    direct = static_cast<Link>(cursor_ + 1);
    insert(fp.hash, direct);
    for (std::size_t i = 0; i < bands; ++i) {
        auto& slots = buckets[i]->slots;
        for (std::size_t j = ways - 1; j; --j) slots[j] = slots[j - 1];
        slots[0] = (keys[i] & tag) | direct;
    }
    cursor_ = (cursor_ + 1) % config_.window;
    return Match::distinct;
}
} // namespace traj
