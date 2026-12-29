#include "internal.hpp"

#include <limits>
#include <stdexcept>

namespace adamw8 {
namespace detail {

// Two digits in [0,180] fit in 15 bits. Write 30 such pairs in 16-bit
// words. The spare top bits store the other two pairs, one bit per word.
void pack64(Byte* dst, const Byte* codes) noexcept {
    const auto pair = [codes](unsigned i) -> unsigned {
        return codes[i] + 181u * codes[i + 32];
    };
    const unsigned extra = pair(30) | (pair(31) << 15);
    for (unsigned i = 0; i < 30; ++i) {
        const unsigned word = pair(i) | (((extra >> i) & 1u) << 15);
        dst[2 * i] = static_cast<Byte>(word);
        dst[2 * i + 1] = static_cast<Byte>(word >> 8);
    }
}

void unpack64(Byte* codes, const Byte* src) noexcept {
    const auto split = [codes](unsigned i, unsigned pair) {
        codes[i] = static_cast<Byte>(pair % 181u);
        codes[i + 32] = static_cast<Byte>(pair / 181u);
    };
    unsigned extra = 0;
    for (unsigned i = 0; i < 30; ++i) {
        const unsigned word = src[2 * i] | (unsigned(src[2 * i + 1]) << 8);
        split(i, word & 0x7fffu);
        extra |= (word >> 15) << i;
    }
    split(30, extra & 0x7fffu);
    split(31, extra >> 15);
}

template<bool Stepping>
static void quantize(Block block, const float* m, const float* v, Scales s) noexcept {
    const auto grid = write_grid(block, s, m, v);
    visit_codes<true>(block.layout, block.m, block.v,
        [&](std::size_t begin, std::size_t end, Byte* cm, Byte* cv, Levels levels) {
            for (auto i = begin; i < end; ++i) {
                const auto noise = Stepping ? thresholds(block.noise, i) : nearest;
                encode_pair(cm[i - begin], cv[i - begin], m[i], v[i], grid, levels, noise, Stepping);
            }
        });
}

void scalar_block(Block block, float* w, const float* g, const Parameters& p) noexcept {
    float m[max_block], v[max_block];
    const auto old = read_grid(block.m, block.v);
    Scales next{};
    visit_codes<false>(block.layout, block.m, block.v,
        [&](std::size_t begin, std::size_t end, const Byte* cm, const Byte* cv, Levels levels) {
            for (auto i = begin; i < end; ++i) {
                decode_pair(m[i], v[i], cm[i - begin], cv[i - begin], old, levels);
                update(w[i], m[i], v[i], g[i], p);
                next.m = std::max(next.m, std::abs(m[i]));
                next.v = std::max(next.v, v[i]);
            }
        });
    quantize<true>(block, m, v, next);
}

} // namespace detail

Moments::Moments(std::size_t count, std::size_t block_size, Mapping mapping)
    : count_(count), block_size_(block_size), mapping_(mapping) {
    if (block_size != 256 && block_size != 2048)
        throw std::invalid_argument("Block size must be 256 or 2048");
    if (mapping != Mapping::linear && mapping != Mapping::power && mapping != Mapping::dynamic)
        throw std::invalid_argument("Invalid mapping");
    if (count > std::numeric_limits<std::size_t>::max() / 2)
        throw std::length_error("Moment state is too large");
    const auto bytes = count + (count && count < detail::group ? sizeof(float) : 0);
    m_.resize(bytes);
    v_.resize(bytes);
}

std::size_t Moments::blocks() const noexcept {
    return count_ / block_size_ + (count_ % block_size_ != 0);
}

Scales Moments::scales(std::size_t block) const {
    if (block >= blocks()) throw std::out_of_range("Block index outside tensor");
    const detail::Layout layout(count_, block_size_, block);
    return detail::read_grid(m_.data() + layout.offset, v_.data() + layout.offset).scales;
}

void Moments::store(std::span<const float> m, std::span<const float> v) {
    if (m.size() != count_ || v.size() != count_)
        throw std::invalid_argument("Moment size mismatch");
    for (std::size_t i = 0; i < count_; ++i)
        if (!std::isfinite(m[i]) || !std::isfinite(v[i]) || v[i] < 0)
            throw std::invalid_argument("Expected finite moments and non-negative variance");
    for (std::size_t b = 0; b < blocks(); ++b) {
        const detail::Layout layout(count_, block_size_, b);
        const auto start = b * block_size_;
        Scales s{};
        for (std::size_t i = start; i < start + layout.count; ++i) {
            s.m = std::max(s.m, std::abs(m[i]));
            s.v = std::max(s.v, v[i]);
        }
        detail::quantize<false>({m_.data() + layout.offset, v_.data() + layout.offset, layout, mapping_},
                                m.data() + start, v.data() + start, s);
    }
}

void Moments::load(std::span<float> m, std::span<float> v) const {
    if (m.size() != count_ || v.size() != count_)
        throw std::invalid_argument("Moment size mismatch");
    for (std::size_t b = 0; b < blocks(); ++b) {
        const detail::Layout layout(count_, block_size_, b);
        const auto start = b * block_size_;
        const auto grid = detail::read_grid(m_.data() + layout.offset, v_.data() + layout.offset);
        detail::visit_codes<false>(layout, m_.data() + layout.offset, v_.data() + layout.offset,
            [&](std::size_t begin, std::size_t end, const detail::Byte* cm, const detail::Byte* cv,
                detail::Levels levels) {
                for (auto i = begin; i < end; ++i)
                    detail::decode_pair(m[start + i], v[start + i], cm[i - begin], cv[i - begin],
                                        grid, levels);
            });
    }
}

} // namespace adamw8
