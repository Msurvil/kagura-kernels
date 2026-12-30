#include "internal.hpp"

namespace serve_json::detail {
namespace {

// A partial escape may represent two disjoint BMP intervals and a range of
// surrogate pairs. Intersect these with the live edges before accepting a byte.
template<class Test>
bool ranges(const Decoder& d, Test test) noexcept {
    auto clip = [&](Index lo, Index hi, Index start, Index end) {
        lo = std::max(lo, start);
        hi = std::min(hi, end);
        return lo <= hi && test(lo, hi);
    };
    if (d.mode == Decoder::slash || d.mode == Decoder::u)
        return test(d.base, d.base + 1023);
    if (d.mode == Decoder::plain || d.mode == Decoder::escaped)
        return test(0, top);
    unsigned shift = d.left * (d.mode == Decoder::utf8 ? 6u : 4u);
    Index lo = d.part << shift;
    Index hi = ((d.part + 1) << shift) - 1;
    if (d.mode == Decoder::utf8) {
        lo = std::max(lo, d.base);
        return clip(lo, hi, 0, 0xd7ff) || clip(lo, hi, 0xe000, top);
    }
    if (d.mode == Decoder::low) {
        if (hi < 0xdc00 || lo > 0xdfff) return false;
        return test(d.base + std::max(lo, 0xdc00u) - 0xdc00,
                    d.base + std::min(hi, 0xdfffu) - 0xdc00);
    }
    if (clip(lo, hi, 0, 0xd7ff) || clip(lo, hi, 0xe000, 0xffff)) return true;
    if (hi < 0xd800 || lo > 0xdbff) return false;
    return test(0x10000 + (std::max(lo, 0xd800u) - 0xd800) * 1024,
                0x103ff + (std::min(hi, 0xdbffu) - 0xd800) * 1024);
}

} // namespace

Index Decoder::read(unsigned char b) noexcept {
    switch (mode) {
    case plain:
        if (b == '"') return close_quote;
        if (b == '\\') { mode = escaped; return more; }
        if (b < 0x20) return dead;
        if (b < 0x80) return b;
        if (b < 0xc2 || b > 0xf4) return dead;
        mode = utf8;
        left = b < 0xe0 ? 1 : b < 0xf0 ? 2 : 3;
        base = left == 1 ? 0x80 : left == 2 ? 0x800 : 0x10000;
        part = b & (0x3f >> left);
        return more;
    case utf8:
        if ((b & 0xc0) != 0x80) return dead;
        part = (part << 6) | (b & 63);
        --left;
        break;
    case escaped:
        mode = plain;
        switch (b) {
        case '"': case '/': case '\\': return b;
        case 'b': return '\b';
        case 'f': return '\f';
        case 'n': return '\n';
        case 'r': return '\r';
        case 't': return '\t';
        case 'u': mode = hex; left = 4; return more;
        default: return dead;
        }
    case slash:
        if (b != '\\') return dead;
        mode = u;
        return more;
    case u:
        if (b != 'u') return dead;
        mode = low;
        left = 4;
        return more;
    case low: case hex: {
        int digit = hex_value(b);
        if (digit < 0) return dead;
        part = (part << 4) | static_cast<Index>(digit);
        --left;
        break;
    }
    }
    if (!ranges(*this, [](Index, Index) { return true; })) return dead;
    if (left) return more;
    if (mode == hex && part >= 0xd800 && part <= 0xdbff) {
        base = 0x10000 + (part - 0xd800) * 1024;
        part = 0;
        mode = slash;
        return more;
    }
    Index cp = mode == low ? base + part - 0xdc00 : part;
    *this = {};
    return cp;
}

Index Machine::step(Index row, Index cp) const noexcept {
    if (row == dead) return dead;
    const Row& r = rows[row];
    auto it = r.first(cp);
    return it == r.edges.end() || it->lo > cp ? dead : it->target;
}

bool Machine::intersects(Index row, Index lo, Index hi, const Properties* blocked) const noexcept {
    const Row& r = rows[row];
    for (auto it = r.first(lo); it != r.edges.end() && it->lo <= hi; ++it)
        if (!blocked || !blocked->covers(rows[it->target].reachable)) return true;
    return false;
}

bool Machine::possible(Index row, const Decoder& decoder, const Properties* blocked) const noexcept {
    return ranges(decoder, [&](Index lo, Index hi) { return intersects(row, lo, hi, blocked); });
}

void Machine::insert(std::u32string_view word, Index id, bool key) {
    if (rows.empty()) rows.emplace_back();
    Index row = 0;
    for (Index cp : word) {
        if (key) rows[row].reachable.add(id);
        Index next = step(row, cp);
        if (next == dead) {
            next = static_cast<Index>(rows.size());
            rows[row].edges.insert(rows[row].first(cp), {cp, cp, next});
            rows.emplace_back();
        }
        row = next;
    }
    if (key) rows[row].reachable.add(id);
    if (rows[row].final != dead) throw SchemaError("duplicate string");
    rows[row].final = id;
}

// For a nonzero integer candidate, the last nonzero fractional position
// determines the minimum positive exponent. With no such digit, the count
// of trailing integer zeros bounds the magnitude of a negative exponent.
bool Number::read(unsigned char b, bool integer) noexcept {
    if (b >= '0' && b <= '9') {
        unsigned n = b - '0';
        switch (phase) {
        case zero: return false;
        case initial: case minus: case digits:
            phase = n || phase == digits ? digits : zero;
            if (integer) {
                if (n) { nonzero = true; trailing = 0; }
                else if (nonzero) ++trailing;
            }
            break;
        case point: case fraction:
            phase = fraction;
            if (integer) {
                ++places;
                if (n) { nonzero = true; last_fraction = places; }
            }
            break;
        case exponent: case sign: case power:
            phase = power;
            if (integer && nonzero) {
                constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
                magnitude = magnitude > (limit - n) / 10 ? limit : magnitude * 10 + n;
                if (negative_power && magnitude > trailing) return false;
            }
            break;
        }
        return true;
    }
    if (b == '-' && phase == initial) phase = minus;
    else if (b == '.' && (phase == zero || phase == digits)) phase = point;
    else if ((b == 'e' || b == 'E') && (phase == zero || phase == digits || phase == fraction))
        phase = exponent;
    else if ((b == '-' || b == '+') && phase == exponent) {
        negative_power = integer && b == '-';
        if (negative_power && last_fraction) return false;
        phase = sign;
    } else return false;
    return true;
}

bool Number::complete(bool integer) const noexcept {
    if (phase != zero && phase != digits && phase != fraction && phase != power) return false;
    return !integer || !last_fraction || (phase == power && magnitude >= last_fraction);
}

} // namespace serve_json::detail
