#include "check.hpp"

#include <algorithm>

namespace {

template<class T>
void verify() {
    using mxfp4::Backend;
    using mxfp4::Block;
    using mxfp4::Mode;
    constexpr mxfp4::Options weighted{Mode::ImportanceWeighted};
    std::array<T, 66> storage;
    storage.fill(T{3});
    std::array<Block, 4> blocks;
    for (auto& block : blocks) block.data.fill(0xaa);
    const auto original = blocks;
    auto input = std::span<T>{storage}.subspan(1, 64);
    auto output = std::span<Block>{blocks}.subspan(1, 2);
    CHECK(mxfp4::encode(std::span<const T>{}, {}));
    CHECK(mxfp4::decode({}, std::span<T>{}));
    CHECK(!mxfp4::encode(input.first(63), output));
    CHECK(!mxfp4::encode(input, output.first(1)));
    CHECK(!mxfp4::encode(input.first(32), output));
    CHECK(!mxfp4::encode(input, output, weighted));
    CHECK(!mxfp4::encode(input, output, weighted, input.first(63)));
    std::array<T, 64> weights{};
    CHECK(!mxfp4::encode(input, output, {}, weights));
    for (auto bad : {-T{1}, std::numeric_limits<T>::infinity(),
                      std::numeric_limits<T>::quiet_NaN()}) {
        weights.back() = bad;
        CHECK(!mxfp4::encode(input, output, weighted, weights));
    }
    CHECK(!mxfp4::encode(input, output, {static_cast<Mode>(77)}));
    CHECK(!mxfp4::encode(input, output, {Mode::AbsMax, static_cast<Backend>(77)}));
    CHECK(!mxfp4::decode(output, input, static_cast<Backend>(77)));
    CHECK(!mxfp4::decode(output, input.first(63)));
    CHECK(!mxfp4::decode(output.first(1), input));
    if (!mxfp4::avx2_available()) {
        CHECK(!mxfp4::encode(input, output, {Mode::AbsMax, Backend::Avx2}));
        CHECK(!mxfp4::decode(output, input, Backend::Avx2));
    }
    CHECK(blocks == original);
    for (T v : storage) CHECK(v == 3);

    weights.fill(1);
    CHECK(mxfp4::encode(input, output, weighted, weights));
    CHECK(blocks.front() == original.front() && blocks.back() == original.back());
    storage.fill(-1);
    CHECK(mxfp4::decode(output, input));
    CHECK(storage.front() == -1 && storage.back() == -1);
    for (T v : input) CHECK(v == 3);
}

} // namespace

int main() {
    ::verify<float>();
    ::verify<double>();
}
