#include "checks.hpp"

#include <limits>
#include <tuple>

namespace test {

using Score = std::tuple<ps::Ticks, ps::Ticks, std::uint64_t, ps::Ticks, std::uint32_t>;

// Independent integer arithmetic for the bandwidths used by this test.
ps::Ticks stall(ps::Ticks cpu, std::uint64_t host_bytes, std::uint64_t copy_bytes,
                std::uint64_t ddr, std::uint64_t pcie, std::uint64_t quantum) {
    const auto duration = cpu * quantum;
    const auto free_bytes = (ddr - pcie) * duration;
    if (host_bytes <= free_bytes || copy_bytes == 0) {
        return 0;
    }
    const auto concurrent_bytes = std::min(duration * pcie, copy_bytes);
    const auto numerator = concurrent_bytes * (host_bytes - free_bytes);
    const auto denominator = pcie * duration * ddr * quantum;
    return (numerator + denominator - 1) / denominator;
}

void exhaustive(const ps::Layer& layer, ps::Workspace& workspace, const ps::Hardware& hw) {
    CHECK(layer.status() == ps::Status::ok);
    const auto table = layer.costs();
    Score best{std::numeric_limits<ps::Ticks>::max(), 0, 0, 0, 0};
    std::uint32_t winner = 0;
    std::array<ps::ExpertId, ps::max_experts> ids{};
    const auto end = 1u << table.size();
    for (std::uint32_t mask = 0; mask < end; ++mask) {
        std::size_t count = 0;
        ps::Ticks cpu = 0;
        ps::Ticks gpu = 0;
        std::uint64_t host_bytes = 0;
        std::uint64_t copy_bytes = 0;
        std::uint32_t priority = 0;
        for (std::size_t i = 0; i < table.size(); ++i) {
            const auto& cost = table[i];
            priority <<= 1;
            if (mask & (1u << i)) {
                ids[count++] = cost.expert.id;
                cpu += cost.cpu_ticks;
                host_bytes += cost.expert.weight_bytes;
            } else {
                gpu += cost.gpu_ticks;
                copy_bytes += cost.expert.weight_bytes;
                ++priority;
            }
        }
        const auto extra = ::test::stall(cpu, host_bytes, copy_bytes,
            static_cast<std::uint64_t>(hw.ddr_gbps), static_cast<std::uint64_t>(hw.pcie_gbps),
            hw.quantum_ns);
        const auto plan = layer.evaluate(std::span{ids}.first(count));
        CHECK(plan.status == ps::Status::ok);
        if (plan.timing.stall_ticks != extra) {
            std::fprintf(stderr, "cpu=%llu host=%llu copy=%llu ddr=%g pcie=%g q=%u extra=%llu got=%llu\n",
                static_cast<unsigned long long>(cpu), static_cast<unsigned long long>(host_bytes),
                static_cast<unsigned long long>(copy_bytes), hw.ddr_gbps, hw.pcie_gbps,
                hw.quantum_ns, static_cast<unsigned long long>(extra),
                static_cast<unsigned long long>(plan.timing.stall_ticks));
        }
        CHECK(plan.timing.stall_ticks == extra);
        CHECK(plan.timing.cpu_ticks == cpu + extra);
        CHECK(plan.timing.gpu_ticks == gpu + extra);
        const Score score{std::max(cpu, gpu) + extra, cpu, host_bytes, gpu, priority};
        if (score < best) {
            best = score;
            winner = mask;
        }
    }

    const auto optimum = layer.optimal(workspace);
    const auto greedy = layer.greedy();
    ::test::partition(layer, optimum);
    ::test::partition(layer, greedy);
    ::test::partition(layer, layer.threshold(32));
    CHECK(optimum.timing.makespan_ticks == std::get<0>(best));
    for (std::size_t i = 0; i < table.size(); ++i) {
        const auto chosen = std::ranges::count(optimum.cpu_set(), table[i].expert.id);
        CHECK(chosen == ((winner >> i) & 1u));
    }
    CHECK(optimum.timing.makespan_ticks <= greedy.timing.makespan_ticks);
    CHECK(greedy.timing.makespan_ticks <= layer.threshold(0).timing.makespan_ticks);
    CHECK(optimum.timing.makespan_ticks <= layer.threshold(256).timing.makespan_ticks);
    CHECK(optimum.timing.makespan_ticks <= layer.threshold(32).timing.makespan_ticks);
}

} // namespace test

int main() {
    ps::Workspace workspace(4096);
    std::uint32_t seed = 12345;
    const auto draw = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return seed >> 8;
    };
    std::array<ps::Expert, 12> experts{};
    for (std::uint32_t trial = 0; trial < 260; ++trial) {
        const auto n = trial % (experts.size() + 1);
        ps::Hardware hw{10, 8, 4, 32, 0.5, 4, 2, 1};
        hw.ddr_gbps = std::array{8, 9, 10, 14}[draw() % 4];
        hw.pcie_gbps = std::array{4, 6, 8}[draw() % 3];
        hw.quantum_ns = std::array{1u, 7u, 16u, 87u}[draw() % 4];
        for (std::uint32_t i = 0; i < n; ++i) {
            const auto bytes = trial % 3 == 0 ? 8192u : 64u * (1 + draw() % 192);
            experts[i] = {90 - 3 * i, 1 + draw() % 256, bytes};
        }
        const ps::Layer layer(std::span{experts}.first(n), hw);
        ::test::exhaustive(layer, workspace, hw);
    }
}
