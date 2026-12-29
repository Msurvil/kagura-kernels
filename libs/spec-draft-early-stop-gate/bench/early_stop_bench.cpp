#include "workloads.hpp"

#include <chrono>
#include <cstdio>
#include <numeric>

namespace {
using namespace replay;
using Clock = std::chrono::steady_clock;
constexpr std::size_t outputs = 32768;
constexpr std::uint32_t seed = 20261229;
constexpr std::size_t trials = 3;

// A synthetic CPU cost for serving a request. Both fixed and adaptive runs
// perform the same dense projection per draft and per verified position.
class ProjectionWork {
    static constexpr std::size_t width = 40;
    using Vector = std::array<float, width>;
    std::array<Vector, width> weights_{};
    Vector state_{};

    void project(float bias) {
        Vector next{};
        for (std::size_t i = 0; i < width; ++i) {
            float sum = bias;
            for (std::size_t j = 0; j < width; ++j) {
                sum += weights_[i][j] * state_[j];
            }
            next[i] = sum;
        }
        state_ = next;
    }

public:
    ProjectionWork() {
        std::mt19937 rng(seed);
        for (auto& row : weights_) {
            for (float& weight : row) {
                weight = static_cast<float>(rng() % 101) / 5000.0f;
            }
        }
    }

    void draft(const Token& token) {
        project(token.probabilities[0]);
    }

    void verify(std::size_t k) {
        for (std::size_t i = 0; i < base_passes + k; ++i) {
            project(0.01f);
        }
    }

    double checksum() const {
        return std::accumulate(state_.begin(), state_.end(), 0.0);
    }
};

struct Result {
    std::array<double, trials> seconds{};
    Stats stats{};
};

void benchmark(Profile profile, const char* name) {
    const auto trace = make_trace(profile, outputs, seed);
    std::array<Result, strategies.size()> results{};
    double checksum = 0.0;
    for (std::size_t trial = 0; trial <= trials; ++trial) {
        for (std::size_t i = 0; i < strategies.size(); ++i) {
            const auto index = (i + 2 * trial) % strategies.size();
            ProjectionWork work;
            const auto start = Clock::now();
            const auto stats = run(trace, trial == 0 ? 1024 : outputs, strategies[index], work);
            checksum += work.checksum();
            const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
            if (trial > 0) {
                results[index].seconds[trial - 1] = seconds;
                results[index].stats = stats;
            }
        }
    }

    std::printf("\n%s  checksum %.9f\n", name, checksum);
    std::printf("strategy       tok/s   us/round   mean K    passes    raw ECE  scaled ECE\n");
    for (std::size_t i = 0; i < strategies.size(); ++i) {
        auto& [times, stats] = results[i];
        std::sort(times.begin(), times.end());
        const auto median = times[trials / 2];
        const auto rounds = static_cast<double>(stats.rounds);
        std::printf("%-11s %8.0f %10.3f %8.3f %9zu", strategies[i].name, outputs / median,
                    median * 1e6 / rounds, static_cast<double>(stats.drafts) / rounds, stats.passes());
        if (strategies[i].fixed_k == 0) {
            std::printf(" %10.4f %11.4f", stats.calibration.raw_ece, stats.calibration.scaled_ece);
        }
        std::putchar('\n');
    }
}
} // namespace

int main() {
    std::printf("Synthetic CPU replay, %zu output tokens, seed %u, median of %zu trials\n",
                outputs, static_cast<unsigned>(seed), trials);
    benchmark(Profile::prose, "prose");
    benchmark(Profile::code, "code");
    benchmark(Profile::random_entropy, "random-entropy");
}
