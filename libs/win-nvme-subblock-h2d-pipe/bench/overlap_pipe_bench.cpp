#include "nvme_pipe/pipeline.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

using namespace nvme_pipe;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

constexpr std::size_t blocks = 16;
constexpr std::size_t request_size = blocks * default_chunk_size;
constexpr std::size_t warmups = 4;
constexpr std::size_t repetitions = 120;
constexpr auto read_time = 350us;
constexpr auto stage_delay = 210us;

double ms(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

struct PendingCopy {
    StageView view;
    StageCompletion token;
};

struct Trial {
    bool bulk;
    std::byte* destination;
    std::array<PendingCopy, blocks> pending{};
    std::size_t arrived = 0;
    std::size_t copied = 0;
    Clock::time_point first_read{};
    Clock::time_point first_stage{};
    Clock::time_point first_done{};

    void stage(const StageView& view) {
        if (copied == 0) {
            first_stage = Clock::now();
        }
        std::memcpy(destination + view.block.request_offset, view.bytes.data(), view.bytes.size());
        std::this_thread::sleep_for(stage_delay);
        if (copied++ == 0) {
            first_done = Clock::now();
        }
    }

    static StageResult on_read(void* context, const StageView& view, StageCompletion done) {
        auto& trial = *static_cast<Trial*>(context);
        if (trial.arrived++ == 0) {
            trial.first_read = Clock::now();
        }
        if (!trial.bulk) {
            trial.stage(view);
            return StageResult::complete;
        }

        // The whole batch fits in the same QD used by streaming. Hold these
        // buffers directly so bulk pays for exactly one downstream copy too.
        trial.pending[trial.arrived - 1] = {view, done};
        if (trial.arrived == blocks) {
            for (const auto& item : trial.pending) {
                trial.stage(item.view);
                if (!item.token.finish()) {
                    std::abort();
                }
            }
        }
        return StageResult::deferred;
    }
};

struct Measurements {
    double read_sum = 0;
    double start_sum = 0;
    double first_sum = 0;
    double makespan = 0;
    std::array<double, repetitions> requests{};

    void report(const char* label) {
        std::sort(requests.begin(), requests.end());
        auto percentile = [&](std::size_t percent) {
            return requests[(percent * repetitions + 99) / 100 - 1];
        };
        const double gib = static_cast<double>(request_size * repetitions) / (1024 * 1024 * 1024);
        std::printf("%-10s %9.3f %11.3f %12.3f %10.3f %9.3f %9.3f %9.3f %8.3f\n",
                    label, read_sum / repetitions, start_sum / repetitions, first_sum / repetitions,
                    makespan, makespan / repetitions, percentile(50), percentile(99),
                    gib * 1000 / makespan);
    }
};

} // namespace

int main() {
    std::vector<std::byte> input(request_size);
    std::vector<std::byte> output(request_size);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<std::byte>((i * 31 + (i >> 19)) & 255);
    }
    StreamingOverlapPipeline pipe(MemorySource{input, {1, read_time}}, {blocks});
    Measurements bulk, streaming;

    for (std::size_t iteration = 0; iteration < repetitions + warmups; ++iteration) {
        for (std::size_t pass = 0; pass < 2; ++pass) {
            const bool is_bulk = (iteration + pass) % 2 == 0;
            std::fill(output.begin(), output.end(), std::byte{0});
            Trial trial{is_bulk, output.data()};
            const auto start = Clock::now();
            const auto id = pipe.try_submit(0, request_size, Trial::on_read, &trial);
            const auto result = pipe.wait_request(id);
            const auto end = Clock::now();
            if (result.status != Status::ok || result.staged != blocks ||
                trial.copied != blocks || input != output) {
                std::fprintf(stderr, "Reassembly or completion check failed\n");
                return EXIT_FAILURE;
            }
            if (iteration >= warmups) {
                auto& metrics = is_bulk ? bulk : streaming;
                metrics.read_sum += ms(trial.first_read - start);
                metrics.start_sum += ms(trial.first_stage - start);
                metrics.first_sum += ms(trial.first_done - start);
                metrics.requests[iteration - warmups] = ms(end - start);
                metrics.makespan += ms(end - start);
            }
        }
    }
    std::printf("%zu requests per mode, %zu MiB each, %zu KiB chunks, QD %zu\n",
                repetitions, request_size / (1024 * 1024), default_chunk_size / 1024, blocks);
    std::printf("Modeled single lane %lld us/read, memcpy + %lld us/stage, all timings in ms\n",
                static_cast<long long>(read_time.count()), static_cast<long long>(stage_delay.count()));
    std::puts("Mode       1st read   1st start   1st staged   Makespan      Mean       p50       p99    GiB/s");
    bulk.report("Bulk");
    streaming.report("Streaming");
    std::printf("Overlap speedup %.3fx\n", bulk.makespan / streaming.makespan);
}
