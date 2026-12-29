// SPDX-License-Identifier: MIT
#include "../support/fixtures.hpp"
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <thread>

namespace {
using namespace iq1s;
using namespace fixtures;
constexpr std::size_t H = 5120, I = 2304;
constexpr std::size_t bytes = (2*I*blocks_for(H) + H*blocks_for(I)) * sizeof(BlockIQ1S);
constexpr std::size_t min_experts = (128u << 20) / bytes + 1;
struct Options {
    std::size_t threads = std::clamp(std::thread::hardware_concurrency(), 2u, 8u);
    std::size_t repeats = 3;
    std::size_t experts = 24;
    Backend backend = Backend::automatic;
};

[[noreturn]] void usage(int status) {
    std::fprintf(stderr,"bench_iq1s_2row [--threads N] [--repeats N] [--experts N >= %zu] "
                        "[--backend auto|avx2|vnni|scalar]\n",min_experts);
    std::exit(status);
}
Options parse(int argc, char** argv) {
    Options opts;
    for (int j = 1; j < argc; ++j) {
        const std::string_view flag = argv[j];
        if (flag == "--help") usage(0);
        if (++j == argc) usage(1);
        const std::string_view text = argv[j];
        if (flag == "--backend") {
            if (text == "avx2") opts.backend = Backend::avx2;
            else if (text == "vnni") opts.backend = Backend::avx_vnni;
            else if (text == "scalar") opts.backend = Backend::scalar;
            else if (text == "auto") opts.backend = Backend::automatic;
            else usage(1);
            continue;
        }
        std::size_t n = 0;
        const auto end = text.data()+text.size();
        const auto [ptr,ec] = std::from_chars(text.data(),end,n);
        if (ec != std::errc{} || ptr != end || !n) usage(1);
        if (flag == "--threads") opts.threads = n;
        else if (flag == "--repeats") opts.repeats = n;
        else if (flag == "--experts" && n >= min_experts) opts.experts = n;
        else usage(1);
    }
    if (opts.backend == Backend::automatic) opts.backend = best_backend();
    if (!supported(opts.backend)) {
        std::fprintf(stderr,"%s unavailable on this CPU\n",name(opts.backend));
        std::exit(1);
    }
    return opts;
}

double median(std::vector<double>& times) {
    std::sort(times.begin(),times.end());
    return 0.5 * (times[(times.size()-1)/2] + times[times.size()/2]);
}
void measure(const Options& opts, const std::vector<Expert>& weights, Executor& pool, std::size_t m) {
    Random rng{48};
    Buffers buf(H,I,m,rng);
    std::vector<float> outputs[2];
    std::vector<double> times[2];
    for (auto& out : outputs) out.resize(weights.size()*m*H);
    for (auto& t : times) t.reserve(opts.repeats);
    auto run = [&](std::size_t id, unsigned mode) {
        auto dst = std::span(outputs[mode]).subspan(id*m*H,m*H);
        if (!forward(weights[id].view(),buf.input,m,buf.scratch(),dst,
                     mode ? Rows::two : Rows::one,opts.backend,&pool)) std::abort();
    };
    // Warm workers and code on the last expert. Always stream from the first
    // expert to the last, even when alternating which implementation runs first.
    run(weights.size()-1,0);
    run(weights.size()-1,1);
    double min_cosine = 1;
    for (std::size_t pass = 0; pass < opts.repeats; ++pass) {
        for (unsigned side : {0u,1u}) {
            const auto mode = side ^ static_cast<unsigned>(pass % 2);
            const auto start = std::chrono::steady_clock::now();
            for (std::size_t id = 0; id < weights.size(); ++id) run(id,mode);
            const auto elapsed = std::chrono::steady_clock::now() - start;
            const auto ms = std::chrono::duration<double,std::milli>(elapsed).count();
            times[mode].push_back(ms/static_cast<double>(weights.size()));
        }
        for (std::size_t id = 0; id < weights.size(); ++id) {
            const auto a = std::span(outputs[0]).subspan(id*m*H,m*H);
            const auto b = std::span(outputs[1]).subspan(id*m*H,m*H);
            const double score = cosine(a,b);
            if (!(score >= 0.9995) || std::memcmp(a.data(),b.data(),a.size_bytes()) != 0) {
                std::fprintf(stderr,"A/B mismatch at expert %zu, M=%zu\n",id,m);
                std::exit(2);
            }
            min_cosine = std::min(min_cosine,score);
        }
    }
    const auto one = median(times[0]), two = median(times[1]);
    std::printf("%7zu %2zu   %11.6f %8.3f   %11.6f %8.3f    %.9f   %9.6fx   %9.6f\n",
                pool.num_threads(),m,one,bytes/(1e6*one),two,bytes/(1e6*two),min_cosine,
                one/two,two/one);
    std::fflush(stdout);
}
} // namespace

int main(int argc, char** argv) {
    const auto opts = parse(argc,argv);
    std::printf("H=%zu I=%zu %s | %zu distinct experts, %.2f MiB | median of %zu sweeps\n",
                H,I,name(opts.backend),opts.experts,static_cast<double>(bytes*opts.experts)/(1<<20),
                opts.repeats);
    std::printf("threads  M   1row ms/exp     GB/s   2row ms/exp     GB/s    A/B cosine    "
                "2/1 speed    2/1 time\n");
    Random rng{2191};
    std::vector<Expert> weights;
    weights.reserve(opts.experts);
    for (std::size_t id = 0; id < opts.experts; ++id) weights.emplace_back(H,I,rng);
    for (const std::size_t n : {std::size_t{1},opts.threads}) {
        Executor pool(n);
        for (std::size_t m : {1u,4u,5u,8u}) measure(opts,weights,pool,m);
        if (opts.threads == 1) break;
    }
}
