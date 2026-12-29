#include "check.hpp"

#include <random>
#include <vector>

namespace {

using mxfp4::Backend;
using mxfp4::Block;
using mxfp4::Mode;

template<class T>
void compare(const std::vector<T>& x, const std::vector<T>& w) {
    const auto backend = mxfp4::avx2_available() ? Backend::Avx2 : Backend::Auto;
    const std::size_t count = x.size() / 32;
    std::vector<Block> scalar(count), fast(count), split(count);
    std::vector<T> reference(x.size()), decoded(x.size());
    for (Mode mode : test::modes) {
        const auto weights = mode == Mode::ImportanceWeighted
                           ? std::span<const T>(w) : std::span<const T>{};
        mxfp4::Options opts{mode, Backend::Scalar, 0x836bad21fbULL, 129};
        CHECK(mxfp4::encode(x, scalar, opts, weights));
        opts.backend = backend;
        CHECK(mxfp4::encode(x, fast, opts, weights));
        CHECK(fast == scalar);
        CHECK(mxfp4::decode(scalar, reference, Backend::Scalar));
        CHECK(mxfp4::decode(fast, decoded, backend));
        CHECK(std::memcmp(reference.data(), decoded.data(), x.size() * sizeof(T)) == 0);

        const auto cut = count / 3;
        const auto nw = weights.empty() ? 0 : cut * 32;
        opts.backend = Backend::Auto;
        CHECK(mxfp4::encode(std::span{x}.first(cut * 32), std::span{split}.first(cut),
                            opts, weights.first(nw)));
        opts.first_block += cut;
        CHECK(mxfp4::encode(std::span{x}.subspan(cut * 32), std::span{split}.subspan(cut),
                            opts, weights.subspan(nw)));
        CHECK(split == scalar);
    }
}

} // namespace

int main() {
    constexpr std::size_t count = 2049;
    std::vector<float> x(count * 32), w(x.size());
    std::mt19937_64 rng(123456);
    for (std::size_t j = 0; j < count; ++j) {
        const int e = static_cast<int>(rng() % 276) - 149;
        for (std::size_t i = j * 32; i < j * 32 + 32; ++i) {
            x[i] = std::ldexp(static_cast<float>(static_cast<int>(rng() % 32769) - 16384), e - 13);
            w[i] = static_cast<float>(rng() % 1024) / 128;
        }
    }
    ::compare(x, w);
    std::vector<double> wide(x.begin(), x.end()), weights(w.begin(), w.end());
    ::compare(wide, weights);
    std::vector<Block> narrow_blocks(count), wide_blocks(count);
    for (auto mode : test::modes) {
        const bool weighted = mode == Mode::ImportanceWeighted;
        CHECK(mxfp4::encode(x, narrow_blocks, {mode},
                            weighted ? std::span<const float>(w) : std::span<const float>{}));
        CHECK(mxfp4::encode(wide, wide_blocks, {mode},
                            weighted ? std::span<const double>(weights) : std::span<const double>{}));
        CHECK(narrow_blocks == wide_blocks);
    }

    // Exercise mixed binades within a block and arbitrary binary64 payloads.
    for (auto& v : wide) v = std::bit_cast<double>(static_cast<std::uint64_t>(rng()));
    ::compare(wide, weights);
    std::printf("Compared scalar with %s\n", mxfp4::avx2_available() ? "AVX2" : "automatic fallback");
}
