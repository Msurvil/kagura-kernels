#include <iq2xxs/iq2xxs.hpp>

#include <algorithm>
#include <barrier>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using namespace iq2xxs;
using std::size_t;
using Clock = std::chrono::steady_clock;

constexpr size_t H = 5120, I = 2304;
constexpr size_t hb = H / block_size, ib = I / block_size;
constexpr size_t blocks = 2 * I * hb + H * ib;
constexpr size_t bytes = blocks * sizeof(BlockIQ2XXS);
constexpr size_t min_bytes = 256 * 1024 * 1024;
constexpr size_t minimum_slabs = (min_bytes + bytes - 1) / bytes;
static_assert(bytes * minimum_slabs >= min_bytes);

size_t experts_per_worker(size_t threads) {
    // Always rotate, even when one expert per worker would fill the pool.
    return std::max<size_t>(2, (minimum_slabs + threads - 1) / threads);
}

void check(bool ok) {
    if (!ok) {
        std::fputs("benchmark kernel failed\n", stderr);
        std::abort();
    }
}

struct Result {
    double ms;
    double checksum;
};

Result measure(const BlockIQ2XXS* weights, const float* x, size_t m, Tile tile,
               size_t threads, size_t passes) {
    const size_t rounds = experts_per_worker(threads);
    std::vector<double> times(passes), sums(threads);
    std::barrier sync(static_cast<std::ptrdiff_t>(threads));
    const auto backend = best_backend();
    const auto worker = [&](size_t id) {
        std::vector<BlockQ8K> qx(m * hb), qi(m * ib);
        std::vector<float> inter(m * I), y(m * H);
        double checksum = 0;
        const auto run = [&](size_t index) {
            const auto* w = weights + index * blocks;
            const auto* down = w + 2 * I * hb;
            if (tile == Tile::two_rows) {
                check(fused_expert_2row({H, I, w, down}, x, m, y.data(), {qx, qi, inter}, backend));
            } else {
                check(quantize_activations_q8k(x, qx.data(), m, H, backend));
                check(swiglu_q8k(w, w + I * hb, qx.data(), m, I, H, inter.data(), backend, I, tile));
                check(quantize_activations_q8k(inter.data(), qi.data(), m, I, backend));
                check(matmul_1row_q8k(down, qi.data(), m, H, I, y.data(), backend));
            }
            for (size_t t = 0; t < m; ++t) checksum += y[t * H + (index * 131) % H];
        };
        // Warm code and scratch with the last slab in this worker's rotation.
        run((rounds - 1) * threads + id);
        checksum = 0;
        for (size_t p = 0; p < passes; ++p) {
            sync.arrive_and_wait();
            const auto start = Clock::now();
            sync.arrive_and_wait();
            const size_t column = (id + p) % threads;
            for (size_t j = 0; j < rounds; ++j) run(j * threads + column);
            sync.arrive_and_wait();
            if (id == 0) {
                const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start);
                times[p] = elapsed.count() / (rounds * threads);
            }
        }
        sums[id] = checksum;
    };
    std::vector<std::thread> pool;
    for (size_t t = 1; t < threads; ++t) pool.emplace_back(worker, t);
    worker(0);
    for (auto& thread : pool) thread.join();
    double checksum = 0;
    for (auto value : sums) checksum += value;
    std::sort(times.begin(), times.end());
    return {(times[(passes - 1) / 2] + times[passes / 2]) * 0.5, checksum};
}

size_t number(std::string_view arg, size_t limit) {
    size_t n = 0;
    const auto [ptr, ec] = std::from_chars(arg.data(), arg.data() + arg.size(), n);
    if (ec != std::errc{} || ptr != arg.data() + arg.size() || !n || n > limit) {
        std::fprintf(stderr, "expected a number in 1..%zu\n", limit);
        std::exit(2);
    }
    return n;
}
} // namespace

int main(int argc, char** argv) {
    if (argc > 3) {
        std::fputs("usage: bench_iq2xxs_2row [threads] [passes]\n", stderr);
        return 2;
    }
    const size_t threads = argc > 1 ? number(argv[1], I / 2)
        : std::clamp<size_t>(std::thread::hardware_concurrency(), 1, I / 2);
    const size_t passes = argc > 2 ? number(argv[2], 1000) : 5;
    const size_t slabs = experts_per_worker(threads) * threads;
    const auto isa = best_backend();
    std::printf("parallel experts H=%zu I=%zu threads=%zu backend=%s slabs=%zu (%.1f MiB) median of %zu passes\n",
                H, I, threads, isa == Backend::avx_vnni ? "avx-vnni" :
                isa == Backend::avx2 ? "avx2" : "scalar", slabs,
                static_cast<double>(slabs * bytes) / (1 << 20), passes);
    std::vector<BlockIQ2XXS> weights(slabs * blocks);
    std::vector<float> x(5 * H);
    std::mt19937 gen(42);
    for (auto& w : weights) {
        w.d = static_cast<std::uint16_t>(0x0c00 + gen() % 1024);
        for (auto& q : w.qs) q = static_cast<std::uint16_t>(gen());
    }
    for (auto& a : x) a = (static_cast<int>(gen() % 2001) - 1000) * 0.001f;
    for (size_t m : {1u, 5u}) {
        double one = 0;
        for (Tile tile : {Tile::one_row, Tile::two_rows}) {
            const auto [ms, checksum] = measure(weights.data(), x.data(), m, tile, threads, passes);
            check(std::isfinite(checksum));
            if (tile == Tile::one_row) one = checksum;
            else check(std::abs(one - checksum) <= 1e-5 * (1 + std::abs(one)));
            std::printf("M=%zu %d-row %8.3f ms/expert %7.2f GB/s  checksum=%.8g\n",
                        m, tile == Tile::one_row ? 1 : 2, ms, bytes / (ms * 1e6), checksum);
        }
    }
}
