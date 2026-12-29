#include <mxfp4/codec.hpp>

#include <stdexcept>
#if defined(MXFP4_HAVE_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace mxfp4 {
#ifdef MXFP4_HAVE_AVX2
bool pack_avx2(const std::uint8_t*, std::uint8_t*) noexcept;
void unpack_avx2(const std::uint8_t*, std::uint8_t*) noexcept;
#endif
namespace {

bool pack_scalar(const std::uint8_t* codes, std::uint8_t* packed) noexcept {
    unsigned combined = 0;
    for (unsigned i = 0; i < 16; ++i) {
        const unsigned lo = codes[2 * i], hi = codes[2 * i + 1];
        combined |= lo | hi;
        packed[i] = static_cast<std::uint8_t>(lo | (hi << 4));
    }
    return combined < 16;
}

void unpack_scalar(const std::uint8_t* packed, std::uint8_t* codes) noexcept {
    for (unsigned i = 0; i < 16; ++i) {
        codes[2 * i] = packed[i] & 15u;
        codes[2 * i + 1] = packed[i] >> 4;
    }
}

} // namespace

bool avx2_available() noexcept {
#if !defined(MXFP4_HAVE_AVX2)
    return false;
#elif defined(_MSC_VER)
    int registers[4]{};
    __cpuid(registers, 0);
    if (registers[0] < 7) return false;
    __cpuidex(registers, 1, 0);
    constexpr int avx_osxsave = (1 << 27) | (1 << 28);
    if ((registers[2] & avx_osxsave) != avx_osxsave || (_xgetbv(0) & 6) != 6)
        return false;
    __cpuidex(registers, 7, 0);
    return (registers[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2");
#endif
}

Codec::Codec(Backend backend)
    : backend_(Backend::scalar), pack_(pack_scalar), unpack_(unpack_scalar) {
    if (backend == Backend::scalar) return;
#ifdef MXFP4_HAVE_AVX2
    if (avx2_available()) {
        backend_ = Backend::avx2;
        pack_ = pack_avx2;
        unpack_ = unpack_avx2;
        return;
    }
#endif
    if (backend == Backend::avx2) throw std::runtime_error("AVX2 unavailable");
}

Block Codec::pack(std::span<const std::uint8_t, 32> codes, std::uint8_t scale) const {
    Block result;
    result.scale = scale;
    if (!pack_(codes.data(), result.packed.data()))
        throw std::domain_error("I8 weight is outside the FP4 code range 0..15");
    return result;
}

Codes Codec::unpack(const Block& block) const noexcept {
    Codes codes;
    unpack_(block.packed.data(), codes.data());
    return codes;
}

} // namespace mxfp4
