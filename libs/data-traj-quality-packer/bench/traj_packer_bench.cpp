#include "traj_packer/pipeline.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace tp = traj_packer;

namespace benchmark {

constexpr std::size_t batch_size = 2048;
constexpr std::size_t batches = 32;
constexpr std::size_t count = batch_size * batches;
constexpr std::size_t window = 2048;
constexpr std::uint32_t context = 4096;

class Verifier final : public tp::Sink {
public:
    Verifier() : pending_(count, 0) {}

    void accepted(const tp::Trajectory& row, tp::Score score) override {
        if (!score.accepted() || row.id % 20 < 4) throw std::runtime_error("unexpected acceptance");
        pending_.at(static_cast<std::size_t>(row.id)) = static_cast<std::uint32_t>(row.token_ids.size());
        ++accepted_count;
    }

    void rejected(const tp::Trajectory& row, tp::Score score) override {
        if (score.accepted() || row.id % 20 >= 4) throw std::runtime_error("unexpected rejection");
        ++rejected_count;
    }

    void packed(const tp::PackedBin& bin) override {
        for (std::size_t d = 0; d < bin.documents.size(); ++d) {
            const auto source = bin.documents[d];
            auto& pending = pending_.at(static_cast<std::size_t>(source.input_index));
            const auto first = bin.cu_seqlens[d];
            const auto last = bin.cu_seqlens[d + 1];
            if (source.id != source.input_index || pending == 0 || last - first != pending) {
                throw std::runtime_error("unexpected document or length");
            }
            const auto base = static_cast<tp::Token>(source.id * context);
            for (auto i = first; i < last; ++i) {
                if (bin.input_ids[i] != base + i - first) throw std::runtime_error("token mismatch");
            }
            emitted_tokens += pending;
            pending = 0;
            ++emitted;
        }
    }

    std::uint64_t accepted_count = 0;
    std::uint64_t rejected_count = 0;
    std::uint64_t emitted = 0;
    std::uint64_t emitted_tokens = 0;

private:
    std::vector<std::uint32_t> pending_;
};

void generate(tp::Pipeline& pipeline, std::mt19937& random, std::size_t id,
              std::array<tp::Token, context>& buffer) {
    const auto kind = id % 20;
    const auto draw = static_cast<std::uint32_t>(random());
    const auto length = kind == 3 ? 12u : 64u + draw % 1537u;
    auto ids = std::span(buffer).first(length);
    if (kind == 2) std::fill(ids.begin(), ids.end(), 0u);
    else std::iota(ids.begin(), ids.end(), static_cast<tp::Token>(id * context));

    const std::array turns{
        tp::Turn{tp::Role::user, 0, length / 4},
        tp::Turn{tp::Role::assistant, length / 4, length / 2},
        tp::Turn{tp::Role::tool, length / 2, length / 2 + 4},
        tp::Turn{tp::Role::assistant, length / 2 + 4, length}
    };
    const std::array code{tp::CodeBlock{length / 4, length / 2}};
    const auto blocks = std::span(code).first(kind == 1 ? 0 : 1);
    const std::array tests{tp::Outcome::passed, kind == 0 ? tp::Outcome::failed : tp::Outcome::passed};
    pipeline.push({id, turns, blocks, tests, ids});
}

} // namespace benchmark

int main() {
    using Clock = std::chrono::steady_clock;
    benchmark::Verifier verifier;
    tp::Pipeline pipeline({{benchmark::context}, benchmark::window}, verifier);
    std::mt19937 random(41729);
    std::array<tp::Token, benchmark::context> buffer{};
    std::array<double, benchmark::batches> latency{};
    tp::Audit audit;
    const auto start = Clock::now();
    for (std::size_t batch = 0; batch < benchmark::batches; ++batch) {
        const auto before = Clock::now();
        for (std::size_t i = 0; i < benchmark::batch_size; ++i) {
            benchmark::generate(pipeline, random, batch * benchmark::batch_size + i, buffer);
        }
        if (batch + 1 == benchmark::batches) audit = pipeline.finish();
        latency[batch] = std::chrono::duration<double, std::milli>(Clock::now() - before).count();
    }
    const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
    std::sort(latency.begin(), latency.end());
    const auto p50 = (latency[(latency.size() - 1) / 2] + latency[latency.size() / 2]) / 2;
    const auto p95 = latency[(latency.size() * 95 + 99) / 100 - 1];
    std::cout << audit.json() << std::fixed << std::setprecision(3)
              << "elapsed_s=" << seconds << " trajectories/sec=" << benchmark::count / seconds
              << " packing_efficiency_pct=" << audit.utilization_pct() << '\n'
              << "batch_size=" << benchmark::batch_size << " batch_p50_ms=" << p50
              << " batch_p95_ms=" << p95 << '\n';
    if (audit.input_count != benchmark::count || verifier.emitted != verifier.accepted_count ||
        verifier.accepted_count != audit.accepted_count || verifier.rejected_count != audit.rejected_count() ||
        verifier.emitted_tokens != audit.accepted_tokens || audit.utilization_pct() <= 98.0) {
        std::cerr << "Conservation, separation or utilization check failed\n";
        return 1;
    }
    return 0;
}
