#include <vnni_iq/gemv.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#  include <emmintrin.h>
#  if defined(_MSC_VER)
#    include <intrin.h>
#  else
#    include <cpuid.h>
#  endif
#endif

namespace {

using namespace vnni_iq;
using clock_type = std::chrono::steady_clock;
constexpr std::size_t blocks = 32;

std::size_t flush_stride() {
#if defined(__x86_64__) || defined(_M_X64)
#  if defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 1);
    const auto b = static_cast<unsigned>(regs[1]);
    const auto d = static_cast<unsigned>(regs[3]);
#  else
    unsigned a, b, c, d;
    __cpuid(1, a, b, c, d);
#  endif
    if (d & (1u << 19)) return ((b >> 8) & 255u) * 8;
#endif
    return 0;
}

void flush(std::span<const std::byte> data, std::size_t step) {
#if defined(__x86_64__) || defined(_M_X64)
    if (step == 0) return;
    for (std::size_t i = 0; i < data.size(); i += step) _mm_clflush(data.data() + i);
    _mm_clflush(&data.back());
    _mm_mfence();
#else
    (void)data;
    (void)step;
#endif
}

struct random_bytes {
    std::uint32_t state = 0x8106c9bf;
    std::uint8_t operator()() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return static_cast<std::uint8_t>(state);
    }
};

double median(std::vector<double>& times) {
    std::sort(times.begin(), times.end());
    return (times[times.size() / 2] + times[(times.size() - 1) / 2]) / 2;
}

template<class W>
bool measure(const char* name, std::size_t mib, std::size_t repeats, options opts) {
    const std::size_t rows = 2 * ((mib * 1024 * 1024 + 2 * blocks * sizeof(W) - 1)
                                  / (2 * blocks * sizeof(W)));
    std::vector<W> weights(rows * blocks);
    std::vector<q8_k> x(opts.m * blocks);
    std::vector<float> y[2];
    std::vector<double> times[2];
    random_bytes random;
    for (auto& w : weights) {
        w.d = static_cast<std::uint16_t>(0x1800 + random());
        for (auto& q : w.qs) q = random();
        if constexpr (std::is_same_v<W, iq2_s>) {
            for (auto& q : w.qh) q = random();
            for (auto& q : w.scales) q = random();
        }
    }
    for (auto& a : x) {
        a.d = (1 + random()) * 0x1p-14f;
        for (std::size_t i = 0; i < block_size; ++i) {
            a.qs[i] = static_cast<std::int8_t>(static_cast<int>(random()) - 128);
            a.bsums[i / 16] += a.qs[i];
        }
    }

    const auto bytes = std::as_bytes(std::span{weights});
    const auto step = flush_stride();
    const auto run = [&](unsigned t) {
        opts.tile = t == 0 ? row_tile::one : row_tile::two;
        return gemv(weights, x, y[t], opts) == status::ok;
    };
    for (unsigned t = 0; t < 2; ++t) {
        y[t].resize(rows * opts.m);
        times[t].reserve(repeats);
        if (!run(t)) return false;
    }
    for (std::size_t i = 0; i < repeats; ++i) {
        for (unsigned j = 0; j < 2; ++j) {
            const unsigned t = j ^ static_cast<unsigned>(i % 2);
            flush(bytes, step);
            const auto start = clock_type::now();
            const bool ok = run(t);
            const auto elapsed = clock_type::now() - start;
            if (!ok) return false;
            times[t].push_back(std::chrono::duration<double>(elapsed).count());
        }
    }

    double dot = 0, aa = 0, bb = 0;
    for (std::size_t i = 0; i < y[0].size(); ++i) {
        const double a = y[0][i], b = y[1][i];
        dot += a * b;
        aa += a * a;
        bb += b * b;
    }
    const double cosine = dot / std::sqrt(aa * bb);
    const double one = median(times[0]), two = median(times[1]);
    const double gb = static_cast<double>(bytes.size()) * 1e-9;
    std::printf("%-7s rows=%zu bytes=%zu  1-row %.3f GB/s  2-row %.3f GB/s  "
                "ratio %.3fx  cosine %.12f\n", name, rows, bytes.size(), gb / one,
                gb / two, one / two, cosine);
    return cosine >= 0.9995;
}

std::size_t positive(std::string_view arg) {
    std::size_t value = 0;
    const auto end = arg.data() + arg.size();
    const auto [ptr, err] = std::from_chars(arg.data(), end, value);
    return err == std::errc{} && ptr == end ? value : 0;
}

const char* isa_name(backend isa) {
    switch (isa) {
        case backend::avx_vnni: return "vnni";
        case backend::avx2: return "avx2";
        case backend::scalar: return "scalar";
        default: return "auto";
    }
}

} // namespace

int main(int argc, char** argv) {
    const auto mib = argc > 1 ? positive(argv[1]) : 256;
    const auto repeats = argc > 2 ? positive(argv[2]) : 5;
    options opts;
    if (argc > 3) opts.m = positive(argv[3]);
    const std::string_view isa = argc > 4 ? argv[4] : "auto";
    opts.isa = best_backend();
    if (isa == "scalar") opts.isa = backend::scalar;
    else if (isa == "avx2") opts.isa = backend::avx2;
    else if (isa == "vnni") opts.isa = backend::avx_vnni;
    const bool valid_isa = isa == "auto" || isa == isa_name(opts.isa);
    if (!valid_isa || argc > 5 || !mib || mib >= (std::numeric_limits<std::size_t>::max() >> 20)
        || !repeats || !opts.m || opts.m > max_m) {
        std::fprintf(stderr, "usage: iq_bench [MiB] [repetitions] [M=1..8] [auto|scalar|avx2|vnni]\n");
        return EXIT_FAILURE;
    }
    if (!supported(opts.isa)) {
        std::fprintf(stderr, "Unsupported backend: %s\n", isa_name(opts.isa));
        return EXIT_FAILURE;
    }
    std::printf("backend=%s K=%zu M=%zu repeats=%zu  %s\n", isa_name(opts.isa),
                block_size * blocks, opts.m, repeats,
                flush_stride() ? "CLFLUSH before each pass" : "streaming only, size above LLC required");
    return measure<iq2_s>("IQ2_S", mib, repeats, opts) &&
           measure<iq3_xxs>("IQ3_XXS", mib, repeats, opts) ? EXIT_SUCCESS : EXIT_FAILURE;
}
