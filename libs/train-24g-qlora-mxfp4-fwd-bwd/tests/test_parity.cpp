#include "support.hpp"

#include <cstring>

using namespace qlora;

void identical(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK(a.size() == b.size());
    CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

template<Adapter T>
void verify(Shape shape, unsigned seed) {
    test::Fixture<T> f(shape, seed);
    auto reference = f;
    Plan<T> scalar(shape, -2.75f, Backend::scalar);
    Plan<T> automatic(shape, -2.75f);
    CHECK(automatic.backend() == (avx2_available() ? Backend::avx2 : Backend::scalar));
    reference.run(scalar);
    for (int repeat = 0; repeat < 2; ++repeat) {
        f.run(automatic);
        identical(f.y, reference.y);
        identical(f.da, reference.da);
        identical(f.db, reference.db);
        identical(f.dx, reference.dx);
    }
}

int main() {
    std::printf("Testing %s\n", avx2_available() ? "AVX2/FMA vs scalar" : "scalar determinism");
    unsigned seed = 0;
    for (std::size_t k : {1, 7, 8, 15, 31, 32, 33, 63, 64, 65, 127, 128, 257, 2048}) {
        for (std::size_t batch : {1, 2, 3, 4, 5, 6, 7, 8, 9, 17}) {
            const Shape shape{7, k, 1 + seed % 19, batch};
            verify<float>(shape, ++seed);
            verify<BFloat16>(shape, ++seed);
        }
    }
    // Unit upstream gradients expose every decoded lane directly through dx.
    test::Fixture<float> f({1, 32, 1, 1});
    f.dy[0] = 1;
    f.a.assign(32, 0);
    Plan<float> plan(f.shape, 0);
    Workspace<float> space(f.scratch);
    auto& block = f.base.front();
    for (std::size_t j = 0; j < 16; ++j)
        block.data[j] = static_cast<std::uint8_t>(j * 16 + (j ^ 7));
    for (unsigned e = 0; e < 256; ++e) {
        block.scale = static_cast<std::uint8_t>(e);
        plan.backward(f.weights(), f.x, f.dy, f.grads(), space);
        std::array<float, 32> expected;
        decode_block<float>(block, expected);
        for (std::size_t j = 0; j < 32; ++j)
            CHECK(f.dx[j] == expected[j] || (std::isnan(f.dx[j]) && std::isnan(expected[j])));
    }
}
