#include "codec.hpp"

#include <algorithm>
#include <cmath>

namespace tk64::detail {
namespace {

constexpr auto crc_table = [] {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < table.size(); ++i) {
        std::uint32_t x = i;
        for (int j = 0; j < 8; ++j) x = (x >> 1) ^ ((x & 1) ? 0x82f63b78u : 0u);
        table[i] = x;
    }
    return table;
}();

bool well_formed(const Top64& sample) {
    if (sample.vocab_size < k || !std::isfinite(sample.logits[0]) ||
        !std::isfinite(sample.logsumexp) || !(sample.p_tail >= 0 && sample.p_tail < 1) ||
        (sample.vocab_size == k && sample.p_tail != 0)) return false;
    for (std::size_t i = 0; i < k; ++i) {
        if (sample.ids[i] >= sample.vocab_size) return false;
        if (i && !(sample.logits[i] <= sample.logits[i - 1])) return false;
    }
    auto sorted = sample.ids;
    std::sort(sorted.begin(), sorted.end());
    return std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end();
}

// Interpret the unsigned modular difference as a signed displacement and
// interleave forward and backward distances. All shifts are unsigned.
std::uint32_t zigzag(std::uint32_t d) noexcept {
    return (d << 1) ^ (0u - (d >> 31));
}

std::uint32_t unzigzag(std::uint32_t x) noexcept {
    return (x >> 1) ^ (0u - (x & 1));
}

Byte* pack_ids(Byte* dst, const Top64& s) noexcept {
    std::uint32_t raw_bits = 0, delta_bits = 0, previous = 0;
    for (auto id : s.ids) {
        raw_bits |= id;
        delta_bits |= zigzag(id - previous);
        previous = id;
    }
    const auto raw_width = static_cast<unsigned>(std::bit_width(raw_bits));
    const auto delta_width = static_cast<unsigned>(std::bit_width(delta_bits));
    const bool delta = delta_width < raw_width;
    const unsigned width = delta ? delta_width : raw_width;
    *dst++ = static_cast<Byte>(width | (delta ? 128u : 0u));
    std::uint64_t bits = 0;
    unsigned used = 0;
    previous = 0;
    for (auto id : s.ids) {
        const std::uint64_t code = delta ? zigzag(id - previous) : id;
        previous = id;
        bits |= code << used;
        used += width;
        while (used >= 8) {
            *dst++ = static_cast<Byte>(bits & 255);
            bits >>= 8;
            used -= 8;
        }
    }
    return dst;
}

const Byte* unpack_ids(const Byte* src, const Byte* end, Top64& s) {
    const unsigned mode = std::to_integer<unsigned>(*src++);
    const auto width = mode & 127u;
    if (width == 0 || width > 32 || static_cast<std::size_t>(end - src) < 8 * width)
        throw ArchiveError("invalid ID bit width");
    const auto mask = (std::uint64_t{1} << width) - 1;
    std::uint64_t bits = 0;
    unsigned used = 0;
    std::uint32_t previous = 0;
    for (auto& id : s.ids) {
        while (used < width) {
            bits |= std::to_integer<std::uint64_t>(*src++) << used;
            used += 8;
        }
        const auto code = static_cast<std::uint32_t>(bits & mask);
        id = (mode & 128) ? previous + unzigzag(code) : code;
        previous = id;
        bits >>= width;
        used -= width;
    }
    return src;
}

Byte* put_gap(Byte* p, unsigned gap) noexcept {
    while (gap >= 128) {
        *p++ = static_cast<Byte>((gap & 127) | 128);
        gap >>= 7;
    }
    *p++ = static_cast<Byte>(gap);
    return p;
}

unsigned get_gap(const Byte*& p, const Byte* end) {
    unsigned value = 0;
    for (unsigned shift = 0; shift <= 14; shift += 7) {
        if (p == end) throw ArchiveError("missing logit gap");
        const auto b = std::to_integer<unsigned>(*p++);
        if (shift == 14 && b > 3) throw ArchiveError("logit gap overflow");
        value |= (b & 127) << shift;
        if (b < 128) {
            if (shift && b == 0) throw ArchiveError("overlong logit gap");
            return value;
        }
    }
    throw ArchiveError("invalid logit gap");
}

constexpr unsigned restart = 65535;
constexpr double scale = 8192;

float restore(float base, unsigned code) noexcept {
    return static_cast<float>(double(base) - code / scale);
}

// A restart stores the exact next FP32 score and starts a new fixed-point run.
// Every ordinary code is relative to the run's base, so errors never accumulate.
Byte* pack_logits(Byte* dst, const Top64& s) noexcept {
    float base = s.logits[0], last = base;
    unsigned prior = 0;
    for (std::size_t i = 1; i < k; ++i) {
        const float x = s.logits[i];
        const double distance = x == base ? 0 : (double(base) - x) * scale;
        unsigned code = distance >= restart ? restart : static_cast<unsigned>(distance + 0.5);
        if (code != restart) {
            const float back = restore(base, code);
            if (back > last || (x != back && std::abs(double(back) - x) > max_logit_error))
                code = restart;
            else last = back;
        }
        dst = put_gap(dst, code - prior);
        if (code == restart) {
            store(dst, std::bit_cast<std::uint32_t>(x));
            dst += 4;
            last = base = x;
            prior = 0;
        } else {
            prior = code;
        }
    }
    return dst;
}

void unpack_logits(const Byte* src, const Byte* end, Top64& s) {
    float base = s.logits[0];
    unsigned code = 0;
    for (std::size_t i = 1; i < k; ++i) {
        code += get_gap(src, end);
        if (code > restart) throw ArchiveError("fixed-point overflow");
        if (code == restart) {
            if (end - src < 4) throw ArchiveError("truncated FP32 restart");
            base = std::bit_cast<float>(load<std::uint32_t>(src));
            src += 4;
            code = 0;
        }
        s.logits[i] = restore(base, code);
    }
    if (src != end) throw ArchiveError("extra record bytes");
}

} // namespace

void Crc32c::update(Bytes bytes) noexcept {
    for (auto b : bytes) state_ = (state_ >> 8) ^ crc_table[(state_ ^ std::to_integer<unsigned>(b)) & 255];
}

std::size_t encode(const Top64& sample, std::span<Byte, max_record> buffer) {
    if (!well_formed(sample)) throw std::invalid_argument("invalid Top64 sample");
    auto* const p = buffer.data();
    store(p, sample.vocab_size);
    store(p + 4, std::bit_cast<std::uint32_t>(sample.logits[0]));
    store(p + 8, std::bit_cast<std::uint64_t>(sample.logsumexp));
    store(p + 16, std::bit_cast<std::uint64_t>(sample.p_tail));
    auto* dst = pack_ids(p + 24, sample);
    return static_cast<std::size_t>(pack_logits(dst, sample) - p);
}

} // namespace tk64::detail

namespace tk64 {

double Top64View::logsumexp() const noexcept {
    return std::bit_cast<double>(detail::load<std::uint64_t>(bytes_.data() + 8));
}

double Top64View::p_tail() const noexcept {
    return std::bit_cast<double>(detail::load<std::uint64_t>(bytes_.data() + 16));
}

Top64 Top64View::decode() const {
    using namespace detail;
    Top64 sample;
    const auto* p = bytes_.data();
    const auto* end = p + bytes_.size();
    sample.vocab_size = load<std::uint32_t>(p);
    sample.logits[0] = std::bit_cast<float>(load<std::uint32_t>(p + 4));
    sample.logsumexp = logsumexp();
    sample.p_tail = p_tail();
    const auto* scores = unpack_ids(p + 24, end, sample);
    unpack_logits(scores, end, sample);
    if (!well_formed(sample)) throw ArchiveError("invalid Top64 sample");
    return sample;
}

} // namespace tk64
