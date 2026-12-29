#include "check.hpp"
#include "pe_tile/calibrator.hpp"
#include "pe_tile/gemv.hpp"

#include <array>
#include <atomic>
#include <barrier>
#include <thread>
#include <vector>

int main() {
    constexpr std::size_t count = 8;
    constexpr std::size_t rows = 4099;
    constexpr std::size_t cols = 33;
    std::vector<float> a(rows * cols);
    std::vector<float> x(cols);
    std::vector<float> ref(rows);
    std::vector<float> output(rows);
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = static_cast<float>(i % 103) * 0.01f;
    }
    for (std::size_t j = 0; j < x.size(); ++j) {
        x[j] = static_cast<float>(j % 5) - 2.25f;
    }
    const auto kernel = pe_tile::select_gemv();
    kernel(a.data(), x.data(), ref.data(), rows, cols);

    std::array<pe_tile::WorkerCalibrator, count> rates{};
    std::array<std::size_t, count> slots{};
    for (std::size_t i = 0; i < count; ++i) {
        CHECK(rates[i].observe(i % 2 ? 25 : 10, 1.0));
    }
    const auto team = pe_tile::classify(rates, slots);
    pe_tile::HeteroTileSplitter plan(rows, 16, team);
    std::vector<std::atomic<unsigned>> visits(rows);
    std::barrier sync(count);
    std::array<std::jthread, count> threads;
    for (std::size_t i = 0; i < count; ++i) {
        threads[i] = std::jthread([&, i] {
            for (unsigned job = 0; job < 40; ++job) {
                if (i == 0) {
                    plan.reset();
                }
                sync.arrive_and_wait();
                const bool guided = job % 2 != 0;
                for (;;) {
                    const auto tile = guided ? plan.claim(slots[i]) : plan.static_tile(slots[i]);
                    if (tile.empty()) {
                        break;
                    }
                    CHECK(tile.begin % 16 == 0 && tile.end() <= rows);
                    for (std::size_t j = tile.begin; j < tile.end(); ++j) {
                        CHECK(visits[j].fetch_add(1, std::memory_order_relaxed) == job);
                    }
                    kernel(a.data() + tile.begin * cols, x.data(),
                           output.data() + tile.begin, tile.rows, cols);
                    if (!guided) {
                        break;
                    }
                }
                sync.arrive_and_wait();
                if (i == 0) {
                    CHECK(output == ref);
                    for (const auto& v : visits) {
                        CHECK(v.load(std::memory_order_relaxed) == job + 1);
                    }
                }
            }
        });
    }
    // Destruction joins all threads before any shared data goes out of scope.
}
