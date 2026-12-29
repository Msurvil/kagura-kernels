#include "workload.hpp"

#include <array>
#include <iostream>

int main() {
    using namespace grad_ckpt;
    constexpr auto model = workload::per_token<40>();
    std::array<Layer, model.size()> layers{};
    std::array<Action, model.size()> actions{};
    std::array<Metrics, 1024> points{};
    Workspace workspace(65536);
    std::cout << "seq_len,batch,status,budget_bytes,step_ns,recompute_ns,exposed_transfer_ns\n";
    for (std::uint32_t seq = 2048; seq <= 32768; seq *= 2) {
        for (std::uint32_t batch = 1; batch <= 8; ++batch) {
            if (scale_per_token(model, seq, batch, layers) != Status::ok) {
                return 1;
            }
            const Problem problem{layers, 24 * GiB, workload::fixed_bytes};
            const auto curve = pareto_curve(problem, actions, workspace, points);
            if (curve.status == Status::infeasible) {
                std::cout << seq << ',' << batch << ",infeasible," << problem.vram_budget << ",,,\n";
                continue;
            }
            if (curve.status != Status::ok) {
                std::cerr << "Curve failed for " << seq << " x " << batch << '\n';
                return 1;
            }
            for (std::size_t i = 0; i < curve.count; ++i) {
                const auto& point = points[i];
                std::cout << seq << ',' << batch << ",ok," << point.peak_gpu_bytes << ','
                          << point.step_ns << ',' << point.recompute_ns << ','
                          << point.exposed_transfer_ns << '\n';
            }
        }
    }
}
