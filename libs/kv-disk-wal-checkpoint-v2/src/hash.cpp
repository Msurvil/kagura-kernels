#include "kvwal/hash.hpp"
#include "binary.hpp"

#include <algorithm>
#if defined(KVWAL_HAVE_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace kvwal {
namespace {

using Word = std::uint64_t;

constexpr Word avalanche(Word x) noexcept {
    x = (x ^ (x >> 31)) * 0x96b371ab1dc532d9ULL;
    x = (x ^ (x >> 27)) * 0xd98f87e67d31b7adULL;
    return x ^ (x >> 32);
}

void scalar_rounds(Word* lanes, const std::byte* data, std::size_t count) noexcept {
    for (; count; --count, data += 32) {
        for (unsigned j = 0; j < 4; ++j) {
            const Word input = detail::load<Word>(data + 8 * j);
            const Word x = (input ^ lanes[j]) + detail::bias;
            const Word product = (x & 0xffffffffULL) * (x >> 32);
            lanes[j] = (std::rotl(x, 23) + product) ^ (lanes[j] + input);
        }
    }
}

constexpr auto checksum_table() noexcept {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < table.size(); ++i) {
        auto c = i;
        for (int j = 0; j < 8; ++j)
            c = (c >> 1) ^ ((c & 1) ? 0x82f63b78U : 0U);
        table[i] = c;
    }
    return table;
}

} // namespace

bool avx2_enabled() noexcept {
#if !defined(KVWAL_HAVE_AVX2)
    return false;
#elif defined(_MSC_VER)
    static const bool enabled = [] {
        int ids[4]{};
        __cpuid(ids, 0);
        if (ids[0] < 7) return false;
        __cpuid(ids, 1);
        constexpr int flags = (1 << 27) | (1 << 28);
        if ((ids[2] & flags) != flags || (_xgetbv(0) & 6) != 6) return false;
        __cpuidex(ids, 7, 0);
        return (ids[1] & 32) != 0;
    }();
    return enabled;
#else
    return __builtin_cpu_supports("avx2") != 0;
#endif
}

Hash64::Hash64(HashMode mode) noexcept
    : round_(scalar_rounds), lanes_{0xff5ae37b69c4d29fULL, 0x15a0c9836d4b71adULL,
                                    0x64fe00219e6a8f53ULL, 0x314dc71523afbacbULL} {
#ifdef KVWAL_HAVE_AVX2
    if (mode == HashMode::automatic && avx2_enabled()) round_ = detail::vector_rounds;
#else
    (void)mode;
#endif
}

void Hash64::update(std::span<const std::byte> bytes) noexcept {
    if (bytes.empty()) return;
    const auto used = static_cast<std::size_t>(length_ % 32);
    length_ += bytes.size();
    if (used) {
        const auto take = std::min(32 - used, bytes.size());
        std::memcpy(tail_.data() + used, bytes.data(), take);
        if (used + take != 32) return;
        round_(lanes_.data(), tail_.data(), 1);
        bytes = bytes.subspan(take);
    }
    const auto blocks = bytes.size() / 32;
    if (blocks) {
        round_(lanes_.data(), bytes.data(), blocks);
        bytes = bytes.subspan(blocks * 32);
    }
    if (!bytes.empty()) std::memcpy(tail_.data(), bytes.data(), bytes.size());
}

Word Hash64::digest() const noexcept {
    auto state = lanes_;
    const auto used = static_cast<std::size_t>(length_ % 32);
    std::array<std::byte, 32> last{};
    std::memcpy(last.data(), tail_.data(), used);
    last[used] = std::byte{0x80};
    scalar_rounds(state.data(), last.data(), 1);
    Word result = length_ * detail::bias;
    for (auto lane : state) result = avalanche(result + lane);
    return result;
}

Word hash64(std::span<const std::byte> bytes, HashMode mode) noexcept {
    Hash64 h(mode);
    h.update(bytes);
    return h.digest();
}

std::uint32_t crc32c(std::span<const std::byte> bytes) noexcept {
    static constexpr auto table = checksum_table();
    std::uint32_t c = ~0U;
    for (auto b : bytes) c = table[(c ^ std::uint32_t(b)) & 255U] ^ (c >> 8);
    return ~c;
}

} // namespace kvwal
