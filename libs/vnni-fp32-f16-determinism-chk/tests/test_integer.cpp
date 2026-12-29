#include "test.hpp"

#include <algorithm>
#include <array>
#include <vector>

using namespace parity;

void check_integer(const WeightBlock& w, const ActivationBlock& x) {
    int raw = 0, centered = 0;
    for (std::size_t i = 0; i < block_size; ++i) {
        raw += w.values[i] * x.values[i];
        centered += w.values[i] * (x.values[i] - 128);
    }
    for (auto b : {Backend::scalar, Backend::automatic, Backend::avx2, Backend::avx_vnni}) {
        if (!available(Kernel::int8, b)) continue;
        CHECK(dot_i32(w.values, x.values, b) == raw);
        CHECK(dot(std::span{&w, 1}, std::span{&x, 1}, b) == static_cast<float>(centered));
    }
}

int main() {
    WeightBlock w;
    ActivationBlock x;
    w.scale = x.scale = 1;
    for (int a : {-128, -127, -1, 0, 1, 127}) {
        w.values.fill(static_cast<std::int8_t>(a));
        for (int b = 0; b <= 255; ++b) {
            x.values.fill(static_cast<std::uint8_t>(b));
            check_integer(w, x);
        }
    }
    SplitMix64 random(1234);
    for (int r = 0; r < 1000; ++r) {
        for (auto& v : w.values) v = static_cast<std::int8_t>(random.next());
        for (auto& v : x.values) v = static_cast<std::uint8_t>(random.next());
        check_integer(w, x);
    }
    if (!available(Kernel::int8, Backend::avx_vnni))
        CHECK(test::rejects([&] { dot_i32(w.values, x.values, Backend::avx_vnni); }));

    for (std::size_t k = 0; k <= 100; ++k) {
        std::vector<float> a(k), b(k);
        for (std::size_t i = 0; i < k; ++i) {
            a[i] = i < 32 ? -2.f : 254.f;
            b[i] = i < 32 ? 4.f : -0.5f;
        }
        std::vector<WeightBlock> wa(blocks_for(k));
        std::vector<ActivationBlock> xb(blocks_for(k));
        pack_weights(a, wa);
        pack_activations(b, xb);
        CHECK(test::close(dot(wa, xb), gold_dot(a, b), 0.001));
        if (k % block_size) {
            CHECK(wa.back().values[k % block_size] == 0);
            CHECK(xb.back().values[k % block_size] == 128);
        }
    }
    std::array<WeightBlock, 1> qw;
    std::array<ActivationBlock, 1> qx;
    pack_weights(std::array{-127.f, -0.5f, 0.5f, 127.f}, qw);
    pack_activations(std::array{-127.f, -0.5f, 0.5f, 127.f}, qx);
    CHECK(qw[0].scale == 1 && qx[0].scale == 1);
    CHECK(qw[0].values[1] == -1 && qw[0].values[2] == 1);
    CHECK(qx[0].values[0] == 1 && qx[0].values[3] == 255);
    pack_weights(std::array{0.f}, qw);
    pack_activations(std::array{0.f}, qx);
    CHECK(qw[0].scale == 0 && qx[0].scale == 0 && dot(qw, qx) == 0);
    CHECK(std::all_of(qx[0].values.begin(), qx[0].values.end(), [](auto v) { return v == 128; }));
    const float tiny = std::numeric_limits<float>::denorm_min();
    pack_weights(std::array{tiny, -tiny}, qw);
    CHECK(qw[0].scale == tiny && qw[0].values[1] == -1);
    CHECK(test::rejects([&] { pack_weights({}, qw); }));
    CHECK(test::rejects([&] { pack_activations(std::array{1.f}, {}); }));
    CHECK(test::rejects([&] { pack_weights(std::array{std::numeric_limits<float>::infinity()}, qw); }));
    CHECK(test::rejects([&] { pack_activations(std::array{std::numeric_limits<float>::quiet_NaN()}, qx); }));
    CHECK(blocks_for(std::numeric_limits<std::size_t>::max()) ==
          std::numeric_limits<std::size_t>::max() / 32 + 1);
}
