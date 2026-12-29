#include "check.hpp"
#include "rdtscp_prof/profiler.hpp"

#include <array>
#include <barrier>
#include <mutex>
#include <thread>

int main() {
    using Profiler = rdtscp_prof::CycleProfiler<2>;
    Profiler total;
    rdtscp_prof::HdrHistogram reference;
    std::mutex mutex;
    std::array<std::thread, 4> workers;
    std::barrier ready(static_cast<std::ptrdiff_t>(workers.size()));
    constexpr std::size_t events = 10000;
    for (std::size_t n = 0; n < workers.size(); ++n) {
        workers[n] = std::thread([&, n] {
            auto& local = Profiler::local();
            CHECK(local.size() == 0 && &local == &Profiler::local());
            const auto root = local.add_bucket("work");
            const auto input = local.add_bucket("samples", root);
            ready.arrive_and_wait();
            for (std::size_t i = 0; i < events; ++i) {
                const auto scope = local.scope(root);
                CHECK(local.record_ticks(input, n * events + i));
            }
            CHECK(local.row(root).count == events);
            const std::lock_guard lock(mutex);
            CHECK(total.merge(local));
        });
    }
    for (auto& worker : workers) {
        worker.join();
    }
    for (std::size_t i = 0; i < workers.size() * events; ++i) {
        CHECK(reference.record(i));
    }
    CHECK(Profiler::local().size() == 0);
    CHECK(total.row(0).count == workers.size() * events);
    CHECK(*total.histogram(1) == reference);
}
