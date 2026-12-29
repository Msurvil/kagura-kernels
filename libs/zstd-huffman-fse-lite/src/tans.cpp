// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <queue>
#include <utility>
#include <vector>

namespace zhl::detail {
namespace {

// Give every observed symbol one slot. The gain in log likelihood from
// increasing f to f+1 is count * log(1+1/f). These gains decrease, so
// taking the largest remaining gain minimizes cross-entropy for this size.
Histogram normalize(const Histogram& counts, ByteView symbols, unsigned size) {
    Histogram freq{};
    std::priority_queue<std::pair<double, unsigned>> gains;
    const auto gain = [&](unsigned s) {
        return counts[s] * std::log1p(1.0 / freq[s]);
    };
    for (auto s : symbols) {
        freq[s] = 1;
        gains.emplace(gain(s), s);
    }
    for (std::size_t used = symbols.size(); used < size; ++used) {
        const unsigned s = gains.top().second;
        gains.pop();
        ++freq[s];
        gains.emplace(gain(s), s);
    }
    return freq;
}

// An odd stride visits every row exactly once modulo a power of two.
Bytes spread(const Histogram& freq, ByteView symbols, unsigned size) {
    Bytes rows(size);
    const unsigned step = (size / 2 + size / 8 + 3) | 1u;
    unsigned pos = 0;
    for (auto s : symbols) {
        for (unsigned i = 0; i < freq[s]; ++i) {
            rows[pos] = s;
            pos = (pos + step) & (size - 1);
        }
    }
    return rows;
}
} // namespace

void encode_tans(ByteView input, const Histogram& counts, ByteView symbols,
                 unsigned log, BitWriter& writer) {
    const unsigned size = 1u << log;
    const auto freq = normalize(counts, symbols, size);
    const auto rows = spread(freq, symbols, size);

    // State is in [L, 2L). For a symbol with frequency f, shift off either
    // b or b-1 bits to get x in [f, 2f), then find its row by rank x-f.
    struct Transform {
        unsigned bits;
        unsigned threshold;
        unsigned start;
        unsigned frequency;
    };
    std::array<Transform, 256> transforms{};
    Histogram cursor{};
    unsigned start = 0;
    for (auto s : symbols) {
        const unsigned bits = log + 1 - static_cast<unsigned>(std::bit_width(freq[s]));
        transforms[s] = {bits, freq[s] << bits, start, freq[s]};
        cursor[s] = start;
        start += freq[s];
    }
    std::vector<unsigned> states(size);
    for (unsigned row = 0; row < size; ++row)
        states[cursor[rows[row]]++] = size + row;

    unsigned state = size;
    for (auto it = input.rbegin(); it != input.rend(); ++it) {
        const auto& t = transforms[*it];
        const unsigned bits = t.bits - static_cast<unsigned>(state < t.threshold);
        writer.put(state, bits);
        state = states[t.start + ((state >> bits) - t.frequency)];
    }
    writer.put(state - size, log);
    // The last frequency is the remainder, so it needs no field.
    for (std::size_t i = symbols.size() - 1; i > 0; --i)
        writer.put(freq[symbols[i - 1]], log);
}

bool decode_tans(BitReader& reader, ByteView symbols, unsigned log,
                 std::size_t size, Bytes& output) {
    const unsigned table_size = 1u << log;
    unsigned left = table_size;
    Histogram freq{};
    for (auto s : symbols.first(symbols.size() - 1)) {
        if (!reader.read(log, freq[s]) || freq[s] == 0 || freq[s] >= left)
            return false;
        left -= freq[s];
    }
    freq[symbols.back()] = left;
    unsigned state;
    if (!reader.read(log, state)) return false;
    // Each zero-bit transition strictly decreases the row index, so there
    // cannot be L consecutive zero-bit transitions in a valid stream.
    if (size / table_size > reader.remaining()) return false;

    struct Entry {
        std::uint16_t base;
        std::uint8_t bits;
        std::uint8_t symbol;
    };
    const auto rows = spread(freq, symbols, table_size);
    std::vector<Entry> table(table_size);
    auto next = freq;
    for (unsigned i = 0; i < table_size; ++i) {
        const auto s = rows[i];
        const unsigned x = next[s]++;
        const unsigned bits = log + 1 - static_cast<unsigned>(std::bit_width(x));
        // x << bits is in [L, 2L), aligned to 2^bits. All possible
        // low-bit suffixes therefore keep the next state inside the table.
        const unsigned base = (x << bits) - table_size;
        table[i] = {static_cast<std::uint16_t>(base), static_cast<std::uint8_t>(bits), s};
    }

    output.resize(size);
    for (auto& s : output) {
        const Entry entry = table[state];
        s = entry.symbol;
        unsigned low;
        if (!reader.read(entry.bits, low)) return false;
        state = entry.base + low;
    }
    return state == 0;
}

} // namespace zhl::detail
