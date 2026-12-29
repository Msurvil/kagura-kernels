// SPDX-License-Identifier: MIT
#include <spec_draft_verify_tree/spec_draft_verify_tree.hpp>

namespace spec_verify {

std::uint32_t Philox::next_u32() noexcept {
    if (cursor_ == words_.size()) {
        auto a = static_cast<std::uint32_t>(block_);
        auto b = static_cast<std::uint32_t>(block_ >> 32);
        auto c = static_cast<std::uint32_t>(stream_);
        auto d = static_cast<std::uint32_t>(stream_ >> 32);
        auto key0 = static_cast<std::uint32_t>(seed_);
        auto key1 = static_cast<std::uint32_t>(seed_ >> 32);
        for (int round = 0; round < 10; ++round) {
            const auto x = std::uint64_t{0xD2511F53} * a;
            const auto y = std::uint64_t{0xCD9E8D57} * c;
            a = static_cast<std::uint32_t>(y >> 32) ^ b ^ key0;
            b = static_cast<std::uint32_t>(y);
            c = static_cast<std::uint32_t>(x >> 32) ^ d ^ key1;
            d = static_cast<std::uint32_t>(x);
            key0 += 0x9E3779B9u;
            key1 += 0xBB67AE85u;
        }
        words_ = {a, b, c, d};
        ++block_;
        cursor_ = 0;
    }
    return words_[cursor_++];
}

double Philox::uniform() noexcept {
    const auto high = static_cast<std::uint64_t>(next_u32()) << 32;
    return static_cast<double>((high | next_u32()) >> 11) * 0x1p-53;
}

}  // namespace spec_verify
