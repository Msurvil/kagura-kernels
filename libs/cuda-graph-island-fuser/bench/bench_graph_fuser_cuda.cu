#include "graph_fuser.cuh"
#include "report.hpp"

namespace {
using namespace graph_fuser;

constexpr std::size_t timed_rounds = 200;
constexpr Word rebind_rounds = 8;

template<class Function>
void require_rejection(Function operation) {
    try {
        operation();
    } catch (const std::logic_error&) {
        return;
    }
    throw std::runtime_error("invalid CUDA replay state accepted");
}

struct Timing {
    double submit_ns, total_ns;
};

Timing time_rounds(CudaReplay& replay, Word& checksum) {
    using Clock = std::chrono::steady_clock;
    auto params = make_parameters(23);
    const auto input = make_input(17);
    for (Word i = 0; i < bench::warmup_rounds; ++i) {
        params.rows[0].post = i;
        checksum += replay.replay(input, params)[0];
    }
    std::array<double, bench::batches> submissions{}, totals{};
    for (std::size_t batch = 0; batch < bench::batches; ++batch) {
        Clock::duration submission_time{};
        const auto start = Clock::now();
        for (Word i = 0; i < timed_rounds; ++i) {
            params.rows[0].post = i;
            const auto before = Clock::now();
            replay.submit(input, params);
            submission_time += Clock::now() - before;
            checksum += replay.finish()[0];
        }
        const auto wall = Clock::now() - start;
        submissions[batch] = std::chrono::duration<double, std::nano>(submission_time).count() /
                             timed_rounds;
        totals[batch] = std::chrono::duration<double, std::nano>(wall).count() / timed_rounds;
    }
    std::sort(submissions.begin(), submissions.end());
    std::sort(totals.begin(), totals.end());
    return {submissions[bench::batches / 2], totals[bench::batches / 2]};
}

void run(std::size_t interval, bool verify_only) {
    const auto dag = make_decode_dag(interval);
    const auto a = split_graph_islands(dag);
    const auto b = fuse_graph_islands(dag);
    CudaReplay split(dag, a), fused(dag, b);
    bench::verify(split, fused, a, b, interval);
    bench::counts(a, b);

    // Exercise a real executable memcpy node update in both directions.
    // New contents on every replay detect a stale or incorrectly rebound source.
    require_rejection([&] { fused.finish(); });
    require_rejection([&] { fused.select_input_slot(2); });
    for (Word i = 1; i <= rebind_rounds; ++i) {
        const auto input = make_input(i * 17u);
        const auto params = make_parameters(i + 91u);
        const auto expected = reference_round(input, params, interval);
        split.select_input_slot(i % 2);
        fused.select_input_slot(i % 2);
        fused.submit(input, params);
        require_rejection([&] { fused.select_input_slot((i + 1) % 2); });
        require_rejection([&] { fused.submit(input, params); });
        if (fused.finish() != expected || split.replay(input, params) != expected) {
            throw std::runtime_error("wrong result after rebinding the upload node");
        }
    }
    if (split.stats().node_rebinds != rebind_rounds || fused.stats().node_rebinds != rebind_rounds) {
        throw std::runtime_error("unexpected number of upload node updates");
    }
    std::size_t rounds = bench::verification_rounds + rebind_rounds;
    if (!verify_only) {
        Word check_a = 0, check_b = 0;
        const auto split_ns = time_rounds(split, check_a);
        const auto fused_ns = time_rounds(fused, check_b);
        rounds += bench::measurement_rounds(timed_rounds);
        if (check_a != check_b) {
            throw std::runtime_error("CUDA replay checksums differ");
        }
        bench::times("CUDA host submission including CPU routes", split_ns.submit_ns, fused_ns.submit_ns);
        bench::times("CUDA wall time including final wait", split_ns.total_ns, fused_ns.total_ns);
    }
    bench::verify_stats(split.stats(), a, rounds);
    bench::verify_stats(fused.stats(), b, rounds);
    std::cout << "  Bit-exact CUDA verification passed, node_rebinds=" << fused.stats().node_rebinds
              << ", live_instantiations=" << fused.stats().live_instantiations << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        const bool verify_only = argc == 2 && std::string_view(argv[1]) == "--verify";
        if (argc != 1 && !verify_only) {
            std::cerr << "Usage: bench_graph_fuser_cuda [--verify]\n";
            return 1;
        }
        if (!graph_fuser::select_cuda_device()) {
            std::cout << "Skipped CUDA replay. Requires a CUDA driver and an sm_86-compatible device.\n";
            return 77;
        }
        run(0, verify_only);
        run(1, verify_only);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
