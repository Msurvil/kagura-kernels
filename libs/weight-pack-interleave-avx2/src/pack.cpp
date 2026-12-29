#include "detail.hpp"

#include <functional>
#include <limits>

namespace wpk {
namespace {

using detail::Byte;
constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());

bool multiply(std::size_t a, std::size_t b, std::size_t& out) noexcept {
    if (b != 0 && a > limit / b) return false;
    out = a * b;
    return true;
}

constexpr std::size_t ceil_div(std::size_t n, std::size_t d) noexcept {
    return n / d + (n % d != 0);
}

bool overlaps(std::span<const Byte> a, std::span<const Byte> b) noexcept {
    if (a.empty() || b.empty()) return false;
    const std::less<const Byte*> before;
    return before(a.data(), b.data() + b.size()) && before(b.data(), a.data() + a.size());
}

// The wire format is little endian, independent of host alignment and struct layout.
template<class UInt>
void write_le(Byte* p, UInt value) noexcept {
    for (std::size_t i = 0; i < sizeof(UInt); ++i) {
        p[i] = static_cast<Byte>((value >> (i * 8)) & 255u);
    }
}

template<class UInt>
UInt read_le(const Byte* p) noexcept {
    UInt result = 0;
    for (std::size_t i = 0; i < sizeof(UInt); ++i) {
        result |= static_cast<UInt>(std::to_integer<unsigned>(p[i])) << (8 * i);
    }
    return result;
}

void write_header(const Layout& l, std::span<Byte> dst, Backend backend) noexcept {
    auto* p = dst.data();
    std::memcpy(p, "WPK1", 4);
    write_le<std::uint32_t>(p + 4, header_bytes);
    write_le(p + 8, l.shape.rows);
    write_le(p + 16, l.shape.k_blocks);
    write_le(p + 24, l.shape.block_bytes);
    write_le(p + 28, l.shape.row_interleave);
    write_le(p + 32, l.shape.k_tile_blocks);
    write_le<std::uint32_t>(p + 36, 0);
    write_le<std::uint64_t>(p + 40, l.tile_stride);
    write_le<std::uint64_t>(p + 48, l.payload_bytes);
    write_le(p + 56, crc32c(dst.subspan(header_bytes), backend));
    write_le(p + 60, crc32c(dst.first(60), backend));
}

template<bool Inverse>
void transform(const Layout& l, const Byte* src, Byte* dst, Backend backend) noexcept {
#ifdef WPK_HAS_AVX2
    if (backend == Backend::automatic && avx2_available()) {
        return detail::interleave_avx2(l, src, dst, Inverse);
    }
#else
    (void)backend;
#endif
    detail::visit_tiles<Inverse>(l, src, dst, [&](const Byte* in, Byte* out, std::size_t stride,
                                                 std::size_t rows, std::size_t blocks) {
        detail::copy_tile<Inverse>(in, out, stride, rows, blocks,
                                   l.shape.row_interleave, l.shape.block_bytes);
    });
}

} // namespace

Status describe(Shape s, Layout& result) noexcept {
    const auto r = s.row_interleave;
    if (s.block_bytes == 0 || (r != 2 && r != 4 && r != 8)) return Status::invalid_shape;
    if (s.rows > limit || s.k_blocks > limit) return Status::overflow;
    const auto n = static_cast<std::size_t>(s.rows);
    const auto k = static_cast<std::size_t>(s.k_blocks);
    Layout l{};
    l.shape = s;
    l.groups = ceil_div(n, r);
    if (k != 0) {
        const auto width = s.k_tile_blocks ? s.k_tile_blocks : k;
        l.tiles_per_group = ceil_div(k, width);
        if (!multiply(width, r, l.tile_stride) ||
            !multiply(l.tile_stride, s.block_bytes, l.tile_stride)) return Status::overflow;
        if (s.k_tile_blocks) {
            if (l.tile_stride > limit - (tile_alignment - 1)) return Status::overflow;
            l.tile_stride = ceil_div(l.tile_stride, tile_alignment) * tile_alignment;
        }
    }
    if (!multiply(n, k, l.raw_bytes) ||
        !multiply(l.raw_bytes, s.block_bytes, l.raw_bytes) ||
        !multiply(l.tiles_per_group, l.tile_stride, l.group_stride) ||
        !multiply(l.groups, l.group_stride, l.payload_bytes) ||
        l.payload_bytes > limit - header_bytes) return Status::overflow;
    l.packed_bytes = header_bytes + l.payload_bytes;
    result = l;
    return Status::ok;
}

Status inspect(std::span<const Byte> src, Layout& result, Backend backend) noexcept {
    if (src.size() < header_bytes) return Status::short_input;
    const auto* p = src.data();
    if (std::memcmp(p, "WPK1", 4) != 0) return Status::invalid_header;
    if (read_le<std::uint32_t>(p + 60) != crc32c(src.first(60), backend))
        return Status::header_crc_mismatch;
    if (read_le<std::uint32_t>(p + 4) != header_bytes || read_le<std::uint32_t>(p + 36) != 0)
        return Status::invalid_header;

    Shape s{read_le<std::uint64_t>(p + 8), read_le<std::uint64_t>(p + 16),
            read_le<std::uint32_t>(p + 24), read_le<std::uint32_t>(p + 28),
            read_le<std::uint32_t>(p + 32)};
    Layout l{};
    if (describe(s, l) != Status::ok || read_le<std::uint64_t>(p + 40) != l.tile_stride ||
        read_le<std::uint64_t>(p + 48) != l.payload_bytes) return Status::invalid_header;
    if (src.size() < l.packed_bytes) return Status::short_input;
    if (read_le<std::uint32_t>(p + 56) != crc32c(src.subspan(header_bytes, l.payload_bytes), backend))
        return Status::payload_crc_mismatch;
    result = l;
    return Status::ok;
}

Status pack(Shape shape, std::span<const Byte> raw, std::span<Byte> packed, Backend backend) noexcept {
    Layout l{};
    const auto status = describe(shape, l);
    if (status != Status::ok) return status;
    if (raw.size() < l.raw_bytes) return Status::short_input;
    if (packed.size() < l.packed_bytes) return Status::short_output;
    packed = packed.first(l.packed_bytes);
    if (overlaps(raw.first(l.raw_bytes), packed)) return Status::overlap;
    transform<false>(l, raw.data(), packed.data() + header_bytes, backend);
    write_header(l, packed, backend);
    return Status::ok;
}

Status unpack(std::span<const Byte> packed, std::span<Byte> raw, Backend backend) noexcept {
    Layout l{};
    const auto status = inspect(packed, l, backend);
    if (status != Status::ok) return status;
    if (raw.size() < l.raw_bytes) return Status::short_output;
    if (overlaps(packed.first(l.packed_bytes), raw.first(l.raw_bytes))) return Status::overlap;
    transform<true>(l, packed.data() + header_bytes, raw.data(), backend);
    return Status::ok;
}

} // namespace wpk
