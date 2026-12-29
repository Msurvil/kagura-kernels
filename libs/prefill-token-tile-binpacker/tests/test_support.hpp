#pragma once

#include "prefill/tile_bin_packer.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace test {

inline void check(bool ok, const char* expression, const char* file, int line) {
    if (!ok) {
        std::fprintf(stderr, "%s(%d) failed  %s\n", file, line, expression);
        std::abort();
    }
}

#define CHECK(...) ::test::check(static_cast<bool>((__VA_ARGS__)), #__VA_ARGS__, __FILE__, __LINE__)

inline constexpr std::array policies{prefill::Policy::Fixed16, prefill::Policy::Fixed32,
                                    prefill::Policy::Fixed64, prefill::Policy::Adaptive};

struct Output {
    std::vector<prefill::Block> blocks;
    std::vector<prefill::ExpertKind> kinds;
    prefill::PackResult result;
};

inline Output pack(std::span<const std::uint32_t> counts, prefill::Options options) {
    const prefill::TileBinPacker packer(options);
    const auto probe = packer.pack(counts, {}, {});
    CHECK(probe.status == (counts.empty() ? prefill::Status::Ok
                                          : prefill::Status::InsufficientStorage));
    Output output;
    output.blocks.resize(static_cast<std::size_t>(probe.block_count));
    output.kinds.resize(counts.size());
    output.result = packer.pack(counts, output.blocks, output.kinds);
    CHECK(output.result.status == prefill::Status::Ok);
    CHECK(output.result.block_count == output.blocks.size());
    return output;
}

}  // namespace test
