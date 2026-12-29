// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <iterator>
#include <vector>

namespace zhl::detail {
namespace {
using Lengths = std::array<unsigned, 256>;
using Codes = std::array<unsigned, 256>;

// Binary package-merge. At each level, pair adjacent items in the cheaper
// denomination and merge those packages with another copy of the leaves.
Lengths package_merge(const Histogram& counts, ByteView symbols, unsigned width) {
    constexpr unsigned package = 256;
    struct Item {
        std::uint64_t weight;
        unsigned symbol;
    };
    const auto less = [](Item a, Item b) {
        return a.weight != b.weight ? a.weight < b.weight : a.symbol < b.symbol;
    };
    std::array<std::vector<Item>, max_log> levels;
    auto& leaves = levels[0];
    for (auto s : symbols) leaves.push_back({counts[s], s});
    std::sort(leaves.begin(), leaves.end(), less);

    std::vector<Item> pairs;
    for (unsigned depth = 1; depth < width; ++depth) {
        const auto& prev = levels[depth - 1];
        pairs.clear();
        for (std::size_t i = 1; i < prev.size(); i += 2)
            pairs.push_back({prev[i - 1].weight + prev[i].weight, package});
        auto& level = levels[depth];
        level.reserve(leaves.size() + pairs.size());
        std::merge(leaves.begin(), leaves.end(), pairs.begin(), pairs.end(),
                   std::back_inserter(level), less);
    }

    // Selected packages always form a prefix of the pairs. Expanding them
    // therefore needs only the prefix length, not pointers to their children.
    Lengths lengths{};
    std::size_t selected = 2 * leaves.size() - 2;
    for (unsigned d = width; d > 0; --d) {
        const auto& level = levels[d - 1];
        assert(selected <= level.size());
        std::size_t children = 0;
        for (std::size_t i = 0; i < selected; ++i) {
            if (level[i].symbol == package) children += 2;
            else ++lengths[level[i].symbol];
        }
        selected = children;
    }
    return lengths;
}

// Codes are consecutive within each length, ordered by byte value.
// Require a complete prefix tree before allowing any decode-table writes.
bool canonical(ByteView symbols, const Lengths& lengths, unsigned width, Codes& codes) {
    std::array<unsigned, max_log + 1> counts{};
    for (auto s : symbols) {
        if (lengths[s] == 0 || lengths[s] > width) return false;
        ++counts[lengths[s]];
    }
    std::array<unsigned, max_log + 1> next{};
    for (unsigned n = 1; n <= width; ++n) {
        next[n] = (next[n - 1] + counts[n - 1]) << 1;
        if (next[n] + counts[n] > (1u << n)) return false;
    }
    if (next[width] + counts[width] != (1u << width)) return false;
    for (auto s : symbols) codes[s] = next[lengths[s]]++;
    return true;
}
} // namespace

void encode_huffman(ByteView input, const Histogram& counts, ByteView symbols,
                    unsigned width, BitWriter& writer) {
    const auto lengths = package_merge(counts, symbols, width);
    Codes codes{};
    [[maybe_unused]] const bool valid = canonical(symbols, lengths, width, codes);
    assert(valid);
    for (auto it = input.rbegin(); it != input.rend(); ++it)
        writer.put(codes[*it], lengths[*it]);
    for (auto it = symbols.rbegin(); it != symbols.rend(); ++it)
        writer.put(lengths[*it], 4);
}

bool decode_huffman(BitReader& reader, ByteView symbols, unsigned width,
                    std::size_t size, Bytes& output) {
    Lengths lengths{};
    for (auto s : symbols)
        if (!reader.read(4, lengths[s])) return false;
    Codes codes{};
    if (!canonical(symbols, lengths, width, codes) || reader.remaining() < size)
        return false;

    struct Entry {
        std::uint8_t symbol;
        std::uint8_t length;
    };
    std::vector<Entry> lookup(1u << width);
    for (auto s : symbols) {
        const unsigned extra = width - lengths[s];
        const unsigned start = codes[s] << extra;
        std::fill_n(lookup.begin() + start, 1u << extra,
                    Entry{s, static_cast<std::uint8_t>(lengths[s])});
    }
    output.resize(size);
    for (auto& s : output) {
        const Entry entry = lookup[reader.peek(width)];
        if (!reader.drop(entry.length)) return false;
        s = entry.symbol;
    }
    return true;
}

} // namespace zhl::detail
