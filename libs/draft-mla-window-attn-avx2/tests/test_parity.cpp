#include "test_support.hpp"

namespace tests {

template<class T>
double exercise() {
    constexpr dm::Config shapes[] = {
        {1, 1, 0, 1, 1, 1, 1},
        {1, 19, 18, 1, 15, 5, 128},
        {9, 9, 7, 9, 5, 5, 11},
        {64, 111, 103, 3, 9, 3, 80},
        {128, 128, 0, 4, 16, 4, 128},
        {191, 205, 75, 7, 15, 3, 97},
        {256, 260, 251, 3, 7, 1, 64},
        {383, 401, 29, 4, 6, 3, 129},
        {384, 384, 383, 2, 16, 4, 128},
        {384, 415, 200, 5, 15, 5, 128}
    };

    double peak = 0;
    for (auto shape : shapes) {
        for (auto seed : {0x2842eU, 0xfe83cU}) {
            Example<T> ex(shape, seed);
            for (auto& x : ex.q) {
                x *= seed == 0x2842eU ? 1.0f : 4.0f;
            }
            for (auto mask : {dm::Mask::causal, dm::Mask::bidirectional_block}) {
                ex.c.mask = mask;
                ex.c.block_size = seed % 5;
                peak = std::max(peak, ex.compare());
                const auto previous = ex.out;
                ex.run();
                tests::check(previous == ex.out, "forward is not deterministic");
            }
        }
    }
    return peak;
}

} // namespace tests

int main() {
    std::printf("Max absolute errors   FP32 %.9g   BF16 %.9g   FP16 %.9g\n",
                tests::exercise<float>(), tests::exercise<dm::BFloat16>(),
                tests::exercise<dm::Float16>());
}
