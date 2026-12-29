#include <iq/codec.hpp>
#include <iq/metrics.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string_view>
#include <vector>

namespace {

constexpr std::size_t side = 2048;
constexpr std::size_t count = side * side;
constexpr std::size_t blocks = count / iq::block_size;

struct generator {
    std::uint32_t state = 0x81e553af;
    std::uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
    float unit() {
        return float(next() >> 8) * 0x1p-24f;
    }
    float normal_sample() {
        float sum = -6;
        for (unsigned i = 0; i < 12; ++i) {
            sum += unit();
        }
        return sum;
    }
};

void fill_slab(std::span<float> x, std::span<float> weights) {
    generator gen;
    std::array<float, side> importance{};
    for (auto& w : importance) {
        w = gen.unit() < 0.125f ? 32.0f : 1.0f;
    }
    for (std::size_t row = 0; row < side; ++row) {
        const float row_scale = (0.75f + 0.5f * gen.unit()) * 0.022f;
        for (std::size_t col = 0; col < side; ++col) {
            const float gain = gen.unit() < 0.005f ? 4.0f : 1.0f;
            x[row * side + col] = row_scale * gain * gen.normal_sample();
            weights[row * side + col] = importance[col];
        }
    }
}

template<class Block>
void run(std::span<const float> x, std::span<const float> weights,
         bool weighted, iq::backend backend) {
    using clock_type = std::chrono::steady_clock;
    std::vector<Block> packed(blocks);
    std::vector<float> decoded(count);
    auto encode_slab = [&] {
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto pos = b * iq::block_size;
            const auto w = weighted ? weights.subspan(pos, iq::block_size)
                                    : std::span<const float>{};
            if (!iq::encode(x.subspan(pos, iq::block_size), packed[b], w, {2, backend})) {
                std::abort();
            }
        }
    };

    encode_slab();
    std::array<double, 5> times{};
    for (double& elapsed : times) {
        const auto start = clock_type::now();
        encode_slab();
        elapsed = std::chrono::duration<double>(clock_type::now() - start).count();
    }
    std::sort(times.begin(), times.end());
    const double seconds = times[times.size() / 2];
    for (std::size_t b = 0; b < blocks; ++b) {
        if (!iq::decode(packed[b], std::span{decoded}.subspan(b * iq::block_size, iq::block_size))) {
            std::abort();
        }
    }
    const auto metrics = iq::evaluate(x, decoded);
    const auto skewed = iq::evaluate(x, decoded, weights);
    if (!metrics || !skewed) {
        std::abort();
    }
    constexpr double bpw = 8.0 * sizeof(Block) / iq::block_size;
    std::printf("%-9s %3.1f %11.2f %10.2f %10.1f %10.3f %10.6f %13.3f\n",
                weighted ? "weighted" : "uniform", bpw, count / (seconds * 1e6),
                seconds * 1e3, seconds * 1e9 / blocks, metrics->sqnr_db,
                metrics->cosine, skewed->sqnr_db);
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--scalar")) {
        std::fprintf(stderr, "usage: iq_codebook_bench [--scalar]\n");
        return 1;
    }
    const auto backend = argc == 2 ? iq::backend::scalar : iq::backend::automatic;
    std::vector<float> x(count), weights(count);
    fill_slab(x, weights);
    std::printf("2048 x 2048, one thread, %s, two iterations, median of five encodes\n",
                backend == iq::backend::automatic && iq::avx2_available() ? "AVX2" : "scalar");
    std::puts("training  bpw  Mweights/s    ms/slab   ns/block   SQNR(dB)     cosine    wSQNR(dB)");
    for (bool weighted : {false, true}) {
        run<iq::block15>(x, weights, weighted, backend);
        run<iq::block20>(x, weights, weighted, backend);
    }
}
