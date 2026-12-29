#include "support.hpp"

namespace test {

template<class Block>
void verify_weighting() {
    test::random_stream stream;
    test::samples weights;
    for (unsigned k = 0; k < weights.size(); ++k) {
        weights[k] = k % 8 == 3 || k % 8 == 6 ? 100.0f : 1.0f;
    }
    double uniform = 0, weighted = 0;
    for (unsigned i = 0; i < 128; ++i) {
        const auto x = stream.signal();
        uniform += test::loss<Block>(x, 2, {}, weights);
        const double refined = test::loss<Block>(x, 2, weights, weights);
        CHECK(refined <= test::loss<Block>(x, 1, weights, weights));
        weighted += refined;
    }
    std::printf("%zu bytes: weighted MSE %.9g -> %.9g, reduction %.2f%%\n",
                sizeof(Block), uniform / 128, weighted / 128, 100 * (1 - weighted / uniform));
    CHECK(weighted < 0.70 * uniform);
}

} // namespace test

int main() {
    test::verify_weighting<iq::block15>();
    test::verify_weighting<iq::block20>();
}
