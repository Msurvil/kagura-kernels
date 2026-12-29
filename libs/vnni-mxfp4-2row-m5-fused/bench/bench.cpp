// SPDX-License-Identifier: MIT
#include <mxfp4/mxfp4.hpp>

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define BENCH_X86
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace {
using namespace mxfp4;
using Clock = std::chrono::steady_clock;
constexpr std::size_t h = 5120;
constexpr std::size_t i = 2304;
constexpr std::size_t workers = 20;
constexpr std::size_t samples = 7;
constexpr std::size_t matrix = i * blocks(h);
constexpr std::size_t weight_bytes = workers * 3 * matrix * sizeof(Block);
static_assert(matrix == h * blocks(i) && weight_bytes >= 256 * 1024 * 1024);

std::size_t cache_line() {
#if defined(BENCH_X86)
#if defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 1);
    const unsigned b = static_cast<unsigned>(regs[1]), d = static_cast<unsigned>(regs[3]);
#else
    unsigned a, b, c, d;
    __cpuid(1, a, b, c, d);
#endif
    if (d & (1u << 19)) return 8 * ((b >> 8) & 255);
#endif
    return 0;
}

void flush(const std::vector<Block>& weights, std::size_t line) {
#if defined(BENCH_X86)
    const auto* bytes = reinterpret_cast<const unsigned char*>(weights.data());
    const auto count = weights.size() * sizeof(Block);
    _mm_clflush(bytes);
    const auto next = line - reinterpret_cast<std::uintptr_t>(bytes) % line;
    for (std::size_t offset = next; offset < count; offset += line) _mm_clflush(bytes + offset);
    _mm_mfence();
#else
    (void)weights;
    (void)line;
#endif
}

void check(Status status) {
    if (status != Status::ok) {
        std::fprintf(stderr, "kernel error %d\n", static_cast<int>(status));
        std::abort();
    }
}

struct Random {
    std::uint32_t state = 0xc4d5a6b7u;
    std::uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
};

struct Job {
    Expert expert;
    std::vector<Q8> input;
    std::vector<Q8> scratch;
    std::vector<float> one, two;

    Job(std::span<const Block> w, std::size_t m, Random& rng)
        : expert{w.first(matrix), w.subspan(matrix, matrix), w.last(matrix)},
          input(m * blocks(h)), scratch(m * blocks(i)), one(h * m), two(h * m) {
        std::vector<float> x(h * m);
        for (auto& v : x) v = static_cast<float>(rng.next() >> 8) * 0x1p-23f - 1;
        check(quantize(h, m, x, input));
    }

    void run(std::size_t m, Backend backend, Rows rows) {
        check(fused_q8({h, i, m}, expert, input, scratch,
                       rows == Rows::one ? one : two, {backend, rows}));
    }

    double validate() const {
        double sum = 0;
        for (std::size_t t = 0; t < one.size(); t += h) {
            double ab = 0, aa = 0, bb = 0;
            for (std::size_t k = t; k < t + h; ++k) {
                const double a = one[k], b = two[k];
                ab += a * b;
                aa += a * a;
                bb += b * b;
                sum += a + b;
            }
            if (!(ab / std::sqrt(aa * bb) >= 0.9995)) {
                std::fputs("row layouts disagree\n", stderr);
                std::exit(1);
            }
        }
        return sum;
    }
};

void measure(const std::vector<Block>& weights, Backend backend, std::size_t m, std::size_t line) {
    Random rng;
    std::vector<Job> jobs;
    jobs.reserve(workers);
    for (std::size_t t = 0; t < workers; ++t) {
        jobs.emplace_back(std::span(weights).subspan(t * 3 * matrix, 3 * matrix), m, rng);
    }

    Clock::time_point start, stop;
    std::barrier ready(workers + 1);
    std::barrier begin(workers + 1, [&]() noexcept { start = Clock::now(); });
    std::barrier end(workers + 1, [&]() noexcept { stop = Clock::now(); });
    std::array<std::array<double, samples>, 2> times{};
    std::array<Rows, samples * 2> schedule;
    for (std::size_t k = 0; k < samples; ++k) {
        schedule[k * 2] = k % 2 ? Rows::two : Rows::one;
        schedule[k * 2 + 1] = k % 2 ? Rows::one : Rows::two;
    }
    std::vector<std::jthread> pool;
    for (auto& job : jobs) {
        pool.emplace_back([&, task = &job] {
            task->run(m, backend, Rows::one);
            task->run(m, backend, Rows::two);
            ready.arrive_and_wait();
            for (auto rows : schedule) {
                begin.arrive_and_wait();
                task->run(m, backend, rows);
                end.arrive_and_wait();
            }
        });
    }

    ready.arrive_and_wait();
    for (std::size_t k = 0; k < schedule.size(); ++k) {
        flush(weights, line);
        begin.arrive_and_wait();
        end.arrive_and_wait();
        times[schedule[k] == Rows::one ? 0 : 1][k / 2] = std::chrono::duration<double>(stop - start).count();
    }
    pool.clear();
    double checksum = 0;
    for (auto& job : jobs) checksum += job.validate();
    for (auto& t : times) std::sort(t.begin(), t.end());
    const auto one = times[0][samples / 2], two = times[1][samples / 2];
    std::printf("M=%zu  1-row %.3f ms %.3f GB/s  2-row %.3f ms %.3f GB/s  %.3fx  checksum %.9g\n",
                m, one * 1000, weight_bytes / one / 1e9, two * 1000, weight_bytes / two / 1e9,
                one / two, checksum);
    std::fflush(stdout);
}

} // namespace

int main(int argc, char** argv) {
    const std::string_view requested = argc == 1 ? "auto" : argv[1];
    auto backend = best_backend();
    if (argc > 2 || (requested != "auto" && requested != "scalar" &&
                     requested != "avx2" && requested != "vnni")) {
        std::fputs("usage: mxfp4_bench [auto|scalar|avx2|vnni]\n", stderr);
        return 2;
    }
    if (requested == "scalar") backend = Backend::scalar;
    else if (requested == "avx2") backend = Backend::avx2;
    else if (requested == "vnni") backend = Backend::vnni;
    const auto line = cache_line();
    if (!available(backend) || !line) {
        std::fputs("requested backend or CLFLUSH unavailable\n", stderr);
        return 2;
    }
    std::printf("backend=%s H=%zu I=%zu threads=%zu logical_cpus=%u weights=%.3f MiB "
                "CLFLUSH=%zu B median of %zu cold sweeps\n",
                backend == Backend::vnni ? "vnni" : backend == Backend::avx2 ? "avx2" : "scalar",
                h, i, workers, std::thread::hardware_concurrency(), weight_bytes / 1048576.0,
                line, samples);
    Random rng;
    std::vector<Block> weights(workers * 3 * matrix);
    for (auto& b : weights) {
        b.exponent = static_cast<std::uint8_t>(120 - rng.next() % 3);
        for (auto& v : b.data) v = static_cast<std::uint8_t>(rng.next());
    }
    for (std::size_t m : {1, 5}) measure(weights, backend, m, line);
}
