#include "../support/workload.hpp"

#include <chrono>
#include <cstdio>
#include <vector>

namespace {
using namespace spec_tree_kv;

template<class Operation>
double measure(unsigned iterations, Operation run) {
    using clock = std::chrono::steady_clock;
    std::array<double, workload::batches> times{};
    for (int i = 0; i < 100; ++i) {
        run();
    }
    for (double& time : times) {
        const auto start = clock::now();
        for (unsigned i = 0; i < iterations; ++i) {
            run();
        }
        const std::chrono::duration<double, std::micro> elapsed = clock::now() - start;
        time = elapsed.count() / iterations;
    }
    return workload::median(times);
}

void verify_bench() {
    constexpr std::size_t vocab = 256;
    std::array<Node, max_nodes> nodes{};
    nodes.fill({prefix, 0});
    NodeId parent = prefix;
    for (auto id : workload::path) {
        nodes[id] = {parent, 1};
        parent = id;
    }
    Tree tree;
    Verification result;
    std::array<Token, max_nodes + 1> argmax{};
    argmax.fill(1);
    std::array<double, vocab> scratch{};
    std::array<double, (max_nodes + 1) * vocab> weights{};
    weights.fill(1);
    const auto q = std::span{weights}.first(max_nodes * vocab);
    Philox rng(1024);
    const auto build = measure(100000, [&] { workload::check(tree.assign(nodes)); });
    const auto greedy = measure(100000, [&] {
        workload::check(verify_greedy(tree, argmax, result));
    });
    const auto sampled = measure(2000, [&] {
        workload::check(verify_stochastic(tree, vocab, weights, q, scratch, rng, result));
    });
    if (result.length != max_depth) {
        std::abort();
    }
    std::printf("CPU nodes=%zu depth=%zu vocab=%zu  masks=%.3f us  greedy=%.3f us  "
                "stochastic=%.3f us\n", tree.size(), result.length, vocab, build, greedy, sampled);
}

} // namespace

int main() {
    verify_bench();
    CompactionPlan plan;
    const auto planning = measure(50000, [&] { plan = workload::make_plan(); });
    std::printf("CPU plan moves=%zu  %.3f us\n", plan.move_count(), planning);
    for (auto width : workload::widths) {
        std::vector<std::byte> pool(workload::capacity * width, std::byte{0x55});
        const auto time = measure(width == 4096 ? 20000 : 1000, [&] {
            workload::check(compact_kv_slots(pool, width, plan));
        });
        std::printf("CPU compact slot_bytes=%zu  %.3f us\n", width, time);
    }
}
