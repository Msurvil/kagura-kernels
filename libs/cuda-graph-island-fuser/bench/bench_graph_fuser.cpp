#include "report.hpp"

#include <vector>

namespace {
using namespace graph_fuser;
constexpr std::size_t timed_rounds = 3000;

// Each host submission publishes one descriptor into a preallocated queue.
// Volatile stores keep the enqueue work observable even with LTO enabled.
double measure_enqueue(const Plan& plan) {
    std::vector<const Step*> queue(plan.steps.size());
    const Step* volatile* slots = queue.data();
    return bench::measure_ns(100000, [&](Word) {
        std::size_t next = 0;
        for (const auto& step : plan.steps) {
            if (step.kind != StepKind::Host) {
                slots[next++] = &step;
            }
        }
    });
}

double measure_replay(Simulator& sim, Word& checksum) {
    auto params = make_parameters(23);
    const auto input = make_input(17);
    return bench::measure_ns(timed_rounds, [&](Word i) {
        params.rows[0].post = i;
        checksum += sim.replay(input, params)[0];
    });
}

void run(std::size_t interval) {
    const auto dag = make_decode_dag(interval);
    const auto a = split_graph_islands(dag);
    const auto b = fuse_graph_islands(dag);
    Simulator split(dag, a), fused(dag, b);
    bench::verify(split, fused, a, b, interval);
    bench::counts(a, b);
    const double split_enqueue = measure_enqueue(a);
    const double fused_enqueue = measure_enqueue(b);
    bench::times("Host enqueue proxy", split_enqueue, fused_enqueue);

    Word check_a = 0, check_b = 0;
    const double split_ns = measure_replay(split, check_a);
    const double fused_ns = measure_replay(fused, check_b);
    bench::times("CPU simulation including copies and arithmetic", split_ns, fused_ns);
    constexpr auto rounds = bench::verification_rounds + bench::measurement_rounds(timed_rounds);
    bench::verify_stats(split.stats(), a, rounds);
    bench::verify_stats(fused.stats(), b, rounds);
    if (check_a != check_b) {
        throw std::runtime_error("timed replay checksums differ");
    }
    std::cout << "  Bit-exact verification passed, live_instantiations="
              << fused.stats().live_instantiations << ", checksum=" << check_a << '\n';
}
} // namespace

int main() {
    try {
        std::cout << "CPU only. Enqueue proxy measures descriptor stores. Gaps count adjacent submissions.\n";
        run(0);
        run(1);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
