#include "check.hpp"

#include <vector>

namespace test {

template<std::size_t N>
void isolate() {
    using namespace xmm_lut;
    std::vector<PackedBlock<N>> w(N);
    std::vector<Result> output(N * 8);
    for (std::size_t row = 0; row < N; ++row) {
        Keys keys{};
        for (unsigned g = 0; g < keys_per_block; ++g)
            keys[g] = static_cast<std::uint16_t>((row + g) % N);
        CHECK(xmm_lut::pack(keys, w[row]));
    }
    for (unsigned g = 0; g < keys_per_block; ++g) {
        Q8 x[8]{};
        for (unsigned lane = 0; lane < 8; ++lane)
            x[lane].values[g * 8 + lane] = 255;
        for (const auto path : {Backend::scalar, Backend::gpr, Backend::direct_xmm}) {
            CHECK(xmm_lut::gemv<N>({N, 1, 8}, w, x, output, {path}) == Status::ok);
            for (std::size_t row = 0; row < N; ++row) {
                const auto entry = xmm_lut::codebook<N>().entries[(row + g) % N].lanes();
                for (unsigned lane = 0; lane < 8; ++lane)
                    CHECK(output[row * 8 + lane].sum == 255 * entry[lane]);
            }
        }
    }
}

} // namespace test

int main() {
    test::isolate<256>();
    test::isolate<2048>();
}
