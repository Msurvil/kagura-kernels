#include "xmm_lut/gemv.hpp"

#include <algorithm>
#include <barrier>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace {

using namespace xmm_lut;
using Clock = std::chrono::steady_clock;
constexpr std::size_t H = 5120;
constexpr std::size_t I = 2304;
constexpr std::size_t matrices = 128;
constexpr std::size_t rows = matrices * I;
constexpr std::size_t blocks = H / block_size;
constexpr std::size_t count = rows * blocks;
constexpr float scale = 0.00371f;
static_assert(H % block_size == 0 && count * sizeof(PackedBlock<256>) > (128u << 20));

struct Config {
    unsigned threads = std::clamp(std::thread::hardware_concurrency(), 1u, 16u);
    unsigned repeats = 5;
    Dot dot = Dot::automatic;
};

[[noreturn]] void fail(const char* message) {
    std::fprintf(stderr, "%s\n", message);
    std::exit(EXIT_FAILURE);
}

Config parse(int argc, char** argv) {
    constexpr auto usage = "direct_xmm_bench [--threads 1..128] [--repeats 1..99] "
                           "[--dot auto|avx2|avx-vnni]";
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag(argv[i]);
        if (flag == "--help") {
            std::puts(usage);
            std::exit(EXIT_SUCCESS);
        }
        if (++i == argc) fail(usage);
        const std::string_view arg(argv[i]);
        if (flag == "--dot") {
            if (arg == "auto") cfg.dot = Dot::automatic;
            else if (arg == "avx2") cfg.dot = Dot::avx2;
            else if (arg == "avx-vnni") cfg.dot = Dot::avx_vnni;
            else fail(usage);
        } else {
            unsigned value{};
            const char* end = arg.data() + arg.size();
            const auto converted = std::from_chars(arg.data(), end, value);
            if (converted.ec != std::errc{} || converted.ptr != end || !value) fail(usage);
            if (flag == "--threads" && value <= matrices) cfg.threads = value;
            else if (flag == "--repeats" && value <= 99) cfg.repeats = value;
            else fail(usage);
        }
    }
    const auto cpu = cpu_features();
    if (!cpu.avx2) fail("The benchmark requires AVX2.");
    if (cfg.dot == Dot::automatic) cfg.dot = cpu.avx_vnni ? Dot::avx_vnni : Dot::avx2;
    if (cfg.dot == Dot::avx_vnni && !cpu.avx_vnni) fail("AVX-VNNI unavailable.");
    return cfg;
}

std::size_t flush_stride() {
#if defined(_M_X64)
    int regs[4];
    __cpuid(regs, 1);
    const unsigned b = static_cast<unsigned>(regs[1]), d = static_cast<unsigned>(regs[3]);
#elif defined(__x86_64__)
    unsigned a, b, c, d;
    __cpuid(1, a, b, c, d);
#else
    constexpr unsigned b = 0, d = 0;
#endif
    return (d & (1u << 19)) ? ((b >> 8) & 255u) * 8 : 0;
}

void evict(std::span<const std::byte> bytes) {
#if defined(__x86_64__) || defined(_M_X64)
    const auto step = flush_stride();
    if (!step) return;
    for (std::size_t i = 0; i < bytes.size(); i += step)
        _mm_clflush(bytes.data() + i);
    _mm_clflush(&bytes.back());
    _mm_mfence();
#else
    (void)bytes;
#endif
}

std::uint8_t next_byte() {
    static std::uint32_t state = 0x6b247581u;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<std::uint8_t>(state);
}

template<std::size_t N>
double measure(const Config& cfg, std::size_t m, Backend path,
               std::span<const PackedBlock<N>> w, std::span<const Q8> x, std::span<Result> y) {
    Clock::time_point begin, end;
    std::barrier start(cfg.threads, [&]() noexcept { begin = Clock::now(); });
    std::barrier finish(cfg.threads, [&]() noexcept { end = Clock::now(); });
    std::vector<std::jthread> workers;
    workers.reserve(cfg.threads);
    for (unsigned t = 0; t < cfg.threads; ++t) {
        workers.emplace_back([&, t] {
            const auto first = matrices * t / cfg.threads * I;
            const auto size = matrices * (t + 1) / cfg.threads * I - first;
            const auto weights = w.subspan(first * blocks, size * blocks);
            const auto output = y.subspan(first * m, size * m);
            evict(std::as_bytes(weights));
            start.arrive_and_wait();
            const auto status = gemv<N>({size, blocks, m}, weights, x, output, {path, cfg.dot, scale});
            finish.arrive_and_wait();
            if (status != Status::ok) fail("Kernel call failed.");
        });
    }
    workers.clear(); // Join before reading either timestamp.
    return std::chrono::duration<double, std::nano>(end - begin).count() / count;
}

double median(std::vector<double>& times) {
    std::sort(times.begin(), times.end());
    return (times[times.size() / 2] + times[(times.size() - 1) / 2]) / 2;
}

bool equal_result(Result a, Result b) {
    return a.sum == b.sum &&
           std::bit_cast<std::uint32_t>(a.scaled) == std::bit_cast<std::uint32_t>(b.scaled);
}

template<std::size_t N>
void benchmark(const Config& cfg) {
    std::vector<PackedBlock<N>> weights(count);
    std::vector<Q8> x(blocks * max_tokens);
    std::vector<Result> gpr(rows * max_tokens), direct(gpr.size());
    for (auto& block : weights)
        for (auto& byte : block.bytes) byte = next_byte();
    for (auto& block : x)
        for (auto& byte : block.values) byte = next_byte();

    constexpr double bytes = sizeof(PackedBlock<N>);
    std::printf("\nLUT=%zu  %.2f MiB packed weights\n", N, count * bytes / (1u << 20));
    std::puts(" M   GPR GB/s  GPR ns/block   XMM GB/s  XMM ns/block  XMM speedup");
    for (std::size_t m = 1; m <= max_tokens; ++m) {
        std::vector<double> g, d;
        auto pass = [&](Backend path) {
            auto& target = path == Backend::gpr ? gpr : direct;
            return measure<N>(cfg, m, path, weights, {x.data(), m * blocks}, target);
        };
        for (unsigned sample = 0; sample <= cfg.repeats; ++sample) {
            double a, b;
            if ((sample + m) % 2) {
                a = pass(Backend::gpr);
                b = pass(Backend::direct_xmm);
            } else {
                b = pass(Backend::direct_xmm);
                a = pass(Backend::gpr);
            }
            if (sample) { g.push_back(a); d.push_back(b); }
            if (!std::equal(gpr.begin(), gpr.begin() + rows * m, direct.begin(), equal_result))
                fail("Backend mismatch.");
        }
        Result reference[max_tokens]{};
        if (gemv<N>({1, blocks, m}, {weights.data(), blocks}, {x.data(), m * blocks},
                    {reference, m}, {Backend::scalar, Dot::automatic, scale}) != Status::ok ||
            !std::equal(reference, reference + m, direct.begin(), equal_result))
            fail("Scalar check failed.");
        const double a = median(g), b = median(d);
        std::printf("%2zu %10.3f %13.3f %10.3f %13.3f %10.3fx\n",
                    m, bytes / a, a, bytes / b, b, a / b);
        std::fflush(stdout);
    }
}

} // namespace

int main(int argc, char** argv) {
    const auto cfg = parse(argc, argv);
    std::printf("H=%zu I=%zu matrices=%zu threads=%u repeats=%u dot=%s flush=%s\n",
                H, I, matrices, cfg.threads, cfg.repeats,
                cfg.dot == Dot::avx_vnni ? "AVX-VNNI" : "AVX2",
                flush_stride() ? "CLFLUSH" : "stream only");
    benchmark<256>(cfg);
    benchmark<2048>(cfg);
}
