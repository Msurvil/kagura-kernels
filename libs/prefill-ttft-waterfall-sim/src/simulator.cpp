#include "ttft/simulator.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ttft {
namespace {

Work make_work(const Model& m, const Step& step, Activity active, bool split) {
    Work w;
    w.active = active;
    w.assignments = static_cast<double>(step.tokens) * m.top_k;
    const double streamed = std::min(active.ram + active.nvme, w.assignments);
    w.cpu_experts = split ? std::min(active.nonresident_singletons, streamed) : 0;
    const double bytes = static_cast<double>(m.expert_bytes);
    w.nvme_bytes = active.nvme * bytes;
    w.cpu_bytes = w.cpu_experts * bytes;
    w.h2d_bytes = (streamed - w.cpu_experts) * bytes;
    w.ddr5_bytes = w.nvme_bytes + w.h2d_bytes + w.cpu_bytes;

    // Two attention products per unmasked query/key pair and three MoE GEMMs.
    const double pairs = step.tokens * (step.context_tokens + (step.tokens + 1.0) / 2.0);
    w.attention_flops = 4.0 * m.hidden * pairs;
    const double per_assignment = 6.0 * m.hidden * m.intermediate;
    w.moe_flops = w.assignments * per_assignment;
    w.cpu_flops = w.cpu_experts * per_assignment;
    w.gpu_flops = w.attention_flops + (w.moe_flops - w.cpu_flops);
    return w;
}

void accumulate(Work& sum, const Work& w) {
    sum.active.vram += w.active.vram;
    sum.active.ram += w.active.ram;
    sum.active.nvme += w.active.nvme;
    sum.active.nonresident_singletons += w.active.nonresident_singletons;
    sum.assignments += w.assignments;
    sum.cpu_experts += w.cpu_experts;
    sum.nvme_bytes += w.nvme_bytes;
    sum.ddr5_bytes += w.ddr5_bytes;
    sum.h2d_bytes += w.h2d_bytes;
    sum.cpu_bytes += w.cpu_bytes;
    sum.attention_flops += w.attention_flops;
    sum.moe_flops += w.moe_flops;
    sum.gpu_flops += w.gpu_flops;
    sum.cpu_flops += w.cpu_flops;
}

double elapsed(const Breakdown& path) {
    return path.nvme + path.pcie + path.gpu + path.cpu;
}

// Every dependency carries the attribution of its entire critical path.
// At a join, retain only the last finisher. The first argument wins ties.
Breakdown later(const Breakdown& a, const Breakdown& b) {
    return elapsed(a) >= elapsed(b) ? a : b;
}

struct Schedule {
    Breakdown disk, memory, link, previous;
    std::array<Breakdown, ring_slots> slots{};
    Demand demand;

    void advance(Step& step, std::uint32_t index, const Hardware& h, bool sequential) {
        const auto& w = step.work;
        const double read = w.nvme_bytes / 1e6 / h.nvme_gbps;
        const double store = w.nvme_bytes / 1e6 / h.ddr5_gbps;
        const double stage = w.h2d_bytes / 1e6 / h.ddr5_gbps;
        const double cpu_load = w.cpu_bytes / 1e6 / h.ddr5_gbps;
        const double copy = w.h2d_bytes / 1e6 / h.pcie_gbps;
        const double attention = w.attention_flops / 1e9 / h.gpu_tflops;
        const double gemm = (w.moe_flops - w.cpu_flops) / 1e9 / h.gpu_tflops;
        const double cpu = w.cpu_flops / 1e9 / h.cpu_tflops;
        demand.nvme += read;
        demand.ddr5 += store + stage + cpu_load;
        demand.pcie += copy;
        demand.gpu += attention;
        demand.gpu += gemm;
        demand.cpu += cpu;

        auto& slot = slots[index % ring_slots];
        auto attended = previous;
        attended.gpu += attention;
        step.attention_end_ms = elapsed(attended);

        // Serialized execution waits for this attention pass before starting I/O.
        // Prefetch can instead start as soon as the oldest slot has retired.
        disk = later(disk, sequential ? attended : slot);
        step.nvme_start_ms = elapsed(disk);
        disk.nvme += read;
        step.nvme_end_ms = elapsed(disk);

        // One shared DDR5 queue. Start DMA once its input is staged so the
        // subsequent CPU weight load can run concurrently with the transfer.
        memory = later(memory, disk);
        memory.nvme += store;
        memory.pcie += stage;
        auto gpu_done = attended;
        if (w.h2d_bytes > 0) {
            link = later(link, memory);
            link.pcie += copy;
            step.h2d_end_ms = elapsed(link);
            gpu_done = later(attended, link);
        }
        memory.cpu += cpu_load;
        step.ddr5_end_ms = elapsed(memory);

        gpu_done.gpu += gemm;
        step.gpu_end_ms = elapsed(gpu_done);
        previous = gpu_done;
        if (w.cpu_experts > 0) {
            auto cpu_done = later(attended, memory);
            cpu_done.cpu += cpu;
            step.cpu_end_ms = elapsed(cpu_done);
            previous = later(gpu_done, cpu_done);
        }
        step.done_ms = elapsed(previous);
        slot = previous;
    }
};

void finish(Result& result, const Schedule& schedule) {
    result.critical_ms = schedule.previous;
    result.ttft_ms = elapsed(result.critical_ms);
    result.tokens_per_second = 1'000.0 * result.prompt_tokens / result.ttft_ms;
    if (!std::isfinite(result.ttft_ms) || !std::isfinite(result.tokens_per_second)) {
        throw std::overflow_error("hardware rates exceed representable simulation range");
    }
    const auto& d = schedule.demand;
    result.demand_ms = d;
    result.sol_ms = std::max({d.nvme, d.ddr5, d.pcie, d.gpu, d.cpu});
    result.sol_pct = 100 * (result.sol_ms / result.ttft_ms);
    const auto pct = [&](double time) { return 100 * (time / result.ttft_ms); };
    const auto& p = result.critical_ms;
    result.bottleneck_pct = {pct(p.nvme), pct(p.pcie), pct(p.gpu), pct(p.cpu)};
}

} // namespace

std::uint32_t Simulator::step_count(Request request, Architecture arch) const {
    if (arch != Architecture::naive && arch != Architecture::ring &&
        arch != Architecture::stacked) {
        throw std::invalid_argument("unknown architecture");
    }
    if (request.prompt_tokens == 0 || request.prompt_tokens > max_prompt ||
        request.prefix_tokens >= request.prompt_tokens ||
        request.skip_tokens >= request.prompt_tokens - request.prefix_tokens) {
        throw std::invalid_argument("prompt must leave at least one fresh token");
    }
    const auto omitted = arch == Architecture::stacked
                             ? request.prefix_tokens + request.skip_tokens : 0U;
    const auto fresh = request.prompt_tokens - omitted;
    const auto chunks = 1 + (fresh - 1) / config_.chunk_tokens;
    return chunks * config_.model.layers;
}

Result Simulator::simulate(Request request, Architecture arch, std::span<Step> steps) const {
    return run(request, arch, {}, steps);
}

Result Simulator::replay(Request request, Architecture arch, std::span<const ExpertId> trace,
                         std::span<Step> steps) const {
    const auto& m = config_.model;
    const auto size = static_cast<std::uint64_t>(m.layers) * request.prompt_tokens * m.top_k;
    if (trace.empty() || trace.size() != size) {
        throw std::invalid_argument("expected a full layer-major prompt trace");
    }
    // Validate even cached and skipped positions before touching caller output.
    if (std::any_of(trace.begin(), trace.end(), [&](ExpertId id) { return id >= m.experts; })) {
        throw std::invalid_argument("expert ID out of range");
    }
    return run(request, arch, trace, steps);
}

Result Simulator::run(Request request, Architecture arch, std::span<const ExpertId> trace,
                      std::span<Step> steps) const {
    Result result;
    result.steps = step_count(request, arch);
    if (!steps.empty() && steps.size() < result.steps) {
        throw std::invalid_argument("insufficient space for step observations");
    }
    const bool stacked = arch == Architecture::stacked;
    const auto prefix = stacked ? request.prefix_tokens : 0U;
    const auto omitted = prefix + (stacked ? request.skip_tokens : 0U);
    const auto fresh = request.prompt_tokens - omitted;
    result.architecture = arch;
    result.hardware = config_.hardware;
    result.prompt_tokens = request.prompt_tokens;
    result.executed_tokens = fresh;

    // Every layer uses the same distribution. At most two chunk sizes occur.
    const auto chunk = std::min(config_.chunk_tokens, fresh);
    const auto remainder = fresh % chunk;
    Activity full, last;
    if (trace.empty()) {
        full = expected_activity(chunk);
        if (remainder != 0) {
            last = expected_activity(remainder);
        }
    }
    Schedule schedule;
    std::uint32_t index = 0;
    const auto& m = config_.model;
    for (std::uint32_t layer = 0; layer < m.layers; ++layer) {
        for (std::uint32_t offset = 0; offset < fresh; offset += chunk) {
            Step step;
            step.layer = layer;
            step.first_token = omitted + offset;
            step.context_tokens = prefix + offset;
            step.tokens = std::min(chunk, fresh - offset);
            auto active = step.tokens == chunk ? full : last;
            if (!trace.empty()) {
                const auto start = (static_cast<std::size_t>(layer) * request.prompt_tokens +
                                    step.first_token) * m.top_k;
                active = replay_activity(trace.subspan(start, step.tokens * m.top_k));
            }
            step.work = make_work(m, step, active, stacked && config_.cpu_singletons);
            accumulate(result.work, step.work);
            schedule.advance(step, index, config_.hardware, arch == Architecture::naive);
            if (!steps.empty()) {
                steps[index] = step;
            }
            ++index;
        }
    }
    finish(result, schedule);
    return result;
}

} // namespace ttft
