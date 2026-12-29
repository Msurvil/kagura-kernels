#include "parity/parity.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace parity;

struct Options {
    std::size_t k{}, m{}, iterations{}, repeats = 3, threads = 4;
    std::uint64_t seed = 42;
    Backend integer = Backend::automatic;
};

void usage() {
    std::cout << "determinism_bench [--k 1..8192] [--m 1..8] [--iterations N] [--seed N]\n"
                 "                  [--repeats N>=2] [--threads N>=1]\n"
                 "                  [--int-backend auto|scalar|avx2|avx-vnni]\n";
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i += 2) {
        const std::string_view key = argv[i];
        if (i + 1 == argc) throw std::invalid_argument("missing value");
        const std::string_view value = argv[i + 1];
        if (key == "--int-backend") {
            for (auto b : {Backend::automatic, Backend::scalar, Backend::avx2, Backend::avx_vnni})
                if (name(b) == value) o.integer = b;
            if (name(o.integer) != value) throw std::invalid_argument("invalid integer backend");
            resolve_backend(Kernel::int8, o.integer);
            continue;
        }
        std::size_t n{};
        auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), n);
        if (error != std::errc{} || end != value.data() + value.size())
            throw std::invalid_argument("expected unsigned decimal integer");
        if (key == "--seed") o.seed = n;
        else if (key == "--k" && n && n <= 8192) o.k = n;
        else if (key == "--m" && n && n <= 8) o.m = n;
        else if (key == "--iterations" && n) o.iterations = n;
        else if (key == "--threads" && n) o.threads = n;
        else if (key == "--repeats" && n >= 2) o.repeats = n;
        else throw std::invalid_argument("unknown option or value outside range");
    }
    return o;
}

DeterminismGate benchmark_gate() {
    DeterminismGate g;
    g.set(Kernel::fp32, {0.999999, 0.00002, 1.});
    g.set(Kernel::fp16, {0.99999, 0.003, 2. / 3});
    g.set(Kernel::bf16, {0.999, 0.02, 2. / 3});
    g.set(Kernel::int8, {0.99, 0.06, 2. / 3});
    return g;
}

template<class Half>
std::vector<Half> encode(const std::vector<float>& input) {
    std::vector<Half> result(input.size());
    std::transform(input.begin(), input.end(), result.begin(), Half::from_float);
    return result;
}

template<class Run>
double latency(Run&& run, std::size_t iterations) {
    using Clock = std::chrono::steady_clock;
    std::array<double, 5> times{};
    for (int i = 0; i < 8; ++i) run();
    for (double& ns : times) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < iterations; ++i) {
            run();
            std::atomic_signal_fence(std::memory_order_seq_cst);
        }
        const auto elapsed = std::chrono::duration<double, std::nano>(Clock::now() - start);
        ns = elapsed.count() / static_cast<double>(iterations);
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

bool verify(const Options& o, std::size_t k, std::size_t m) {
    const auto policy = benchmark_gate();
    const auto blocks = blocks_for(k);
    std::vector<float> w(m * k), x(k), out(m), scratch(m), quantized(m);
    std::vector<double> gold(m);
    // Holding the seed and K fixed makes smaller matrices prefixes of larger ones.
    generate(Pattern::normal, o.seed ^ k, w, x);
    const float factor = 1.f / std::sqrt(static_cast<float>(k));
    for (float& v : w) v *= factor;
    gold_gemv(w, x, gold);
    std::vector<WeightBlock> qw(m * blocks);
    std::vector<ActivationBlock> qx(blocks);
    for (std::size_t row = 0; row < m; ++row)
        pack_weights(std::span{w}.subspan(row * k, k), std::span{qw}.subspan(row * blocks, blocks));
    pack_activations(x, qx);

    const std::array<std::size_t, 2> counts{1, o.threads};
    bool passed = true;
    auto measure = [&]<class W, class X>(Kernel kernel, const std::vector<W>& matrix,
                                         const std::vector<X>& input) {
        const auto backend = resolve_backend(kernel, kernel == Kernel::int8 ? o.integer : Backend::automatic);
        auto run = [&](std::span<float> dest, std::size_t threads) {
            gemv(matrix, input, dest, {backend, threads});
        };
        const auto repeats = check_repeatability(out, scratch, counts, o.repeats, run);
        const auto metrics = evaluate(gold, out, 3);
        const auto report = policy.assess(kernel, metrics, repeats);
        if (kernel == Kernel::int8) quantized = out;
        const auto vs_integer = evaluate(out, quantized, 3);
        const auto bytes = matrix.size() * sizeof(W) + input.size() * sizeof(X) + m * sizeof(float);
        const auto iterations = o.iterations ? o.iterations : std::max<std::size_t>(32, (1u << 22) / bytes);
        const double ns = latency([&] { run(scratch, 1); }, iterations);
        std::cout << k << ',' << m << ',' << name(kernel) << ',' << name(backend) << ','
                  << iterations << ',' << ns << ',' << static_cast<double>(bytes) / ns << ','
                  << metrics.cosine << ',' << metrics.max_abs_err << ',' << metrics.top_k_overlap
                  << ',' << repeats.runs << ',' << (repeats.bit_exact ? "yes" : "no")
                  << ',' << (report.passed() ? "pass" : "fail") << ',' << vs_integer.cosine
                  << ',' << vs_integer.max_abs_err << '\n';
        for (const auto& v : report.failures()) {
            std::cerr << name(kernel) << " K=" << k << " M=" << m << " failed " << name(v.check)
                      << " observed=" << v.observed << " limit=" << v.limit << '\n';
            passed = false;
        }
    };
    measure(Kernel::int8, qw, qx);
    measure(Kernel::fp32, w, x);
    measure(Kernel::fp16, encode<Fp16>(w), encode<Fp16>(x));
    measure(Kernel::bf16, encode<Bf16>(w), encode<Bf16>(x));
    return passed;
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        usage();
        return 0;
    }
    try {
        const auto o = parse(argc, argv);
        std::cout << std::setprecision(17)
                  << "K,M,kernel,backend,iterations,ns_per_gemv,GB_per_s,cosine,max_abs_err,"
                     "overlap_at_3,runs,bit_exact,gate,int8_cosine,int8_max_abs_err\n";
        bool passed = true;
        for (std::size_t k = o.k ? o.k : 256; k <= 8192; k *= 2) {
            for (std::size_t m = o.m ? o.m : 1; m <= 8; ++m) {
                if (!verify(o, k, m)) passed = false;
                if (o.m) break;
            }
            if (o.k) break;
        }
        return passed ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        usage();
        return 2;
    }
}
