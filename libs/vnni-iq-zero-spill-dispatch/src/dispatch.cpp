#include "internal.hpp"

namespace vnni_iq {
namespace {

int scalar_weight(Format f, const std::uint8_t* row, std::size_t k) noexcept {
    if (f == Format::iq2) {
        const unsigned byte = row[32 * (k / 128) + k % 32];
        return detail::two[(byte >> (2 * (k / 32 % 4))) & 3];
    }
    const auto index = f == Format::iq1_5 ? 32 * (k / 64) + k % 32 : k;
    const auto* base = row + (index / 256) * 96 + index % 32;
    const auto part = index / 32 % 8;
    const unsigned code = part < 6
        ? (base[part / 2 * 32] >> (part % 2 * 3)) & 7
        : (base[(part - 6) * 32] >> 6) | (((base[64] >> part) & 1) << 2);
    if (f == Format::iq3) return detail::three[code];
    return (k % 64 < 32 ? detail::pair_a : detail::pair_b)[code];
}

void suffix(Format f, const Problem& p, std::size_t first, std::size_t stride) noexcept {
    for (std::size_t r = 0; r < p.rows; ++r) {
        for (std::size_t t = 0; t < p.tokens; ++t) {
            auto& dst = p.output[r * p.tokens + t];
            std::int32_t sum = first ? dst : 0;
            for (std::size_t k = first; k < p.columns; ++k)
                sum += scalar_weight(f, p.packed.data() + r * stride, k) *
                       p.activations[t * p.columns + k];
            dst = sum;
        }
    }
}

Status execute(Format f, const Problem& p, Backend backend, unsigned rows, unsigned tokens,
               detail::Lookup avx, detail::Lookup vnni) noexcept {
    if (!valid_format(f) || p.columns > max_columns) return Status::invalid_shape;
    if (!available(backend)) return Status::unsupported_backend;
    if (!p.rows || !p.tokens) return Status::ok;
    const auto stride = layout(f, p.columns).bytes_per_row;
    if (p.rows > p.output.size() / p.tokens ||
        (p.columns && (p.tokens > p.activations.size() / p.columns ||
                       p.rows > p.packed.size() / stride))) return Status::short_buffer;
    if (backend == Backend::automatic) backend = best_backend();
    const auto full = backend == Backend::scalar ? 0 :
                      p.columns / block_columns(f) * block_columns(f);
    if (full) {
        const auto lookup = backend == Backend::avx2 ? avx : vnni;
        for (std::size_t t = 0; t < p.tokens;) {
            const auto tile = rows ? Tile{rows, tokens, tokens, 0} :
                                     next_tile(f, p.tokens - t, p.rows);
            for (std::size_t r = 0; r < p.rows;) {
                unsigned height = tile.row_unroll;
                while (height > p.rows - r) height /= 2;
                const auto kernel = lookup(f, height, tile.active_tokens);
                if (!kernel) return Status::invalid_tile;
                do {
                    kernel({p.packed.data() + r * stride,
                            p.activations.data() + t * p.columns,
                            p.output.data() + r * p.tokens + t, stride, p.columns, p.tokens});
                    r += height;
                } while (p.rows - r >= height);
            }
            t += tile.active_tokens;
        }
    }
    if (!full || full < p.columns) suffix(f, p, full, stride);
    return Status::ok;
}

} // namespace

Status gemv(Format f, const Problem& p, Backend backend) noexcept {
    return execute(f, p, backend, 0, 0, detail::avx2_kernel, detail::vnni_kernel);
}

Status detail::fixed(Format f, const Problem& p, Backend b, unsigned r, unsigned t) noexcept {
    if (!YmmRegisterBudgetModel::accepts(f, r, t) || p.rows % r || p.tokens % t)
        return Status::invalid_tile;
    return execute(f, p, b, r, t, avx2_kernel, vnni_kernel);
}

#if defined(IQ_CONTROLS)
Status detail::forced(Format f, const Problem& p, Backend b, unsigned r, unsigned t) noexcept {
    if ((r != 1 && r != 2 && r != 4) ||
        (t != 1 && t != 2 && t != 4 && t != 5 && t != 8) || p.rows % r || p.tokens % t)
        return Status::invalid_tile;
    return execute(f, p, b, r, t, forced_avx2, forced_vnni);
}

#endif

} // namespace vnni_iq
