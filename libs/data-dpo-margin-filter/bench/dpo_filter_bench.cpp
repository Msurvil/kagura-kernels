#include <dpo/dpo.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::size_t epochs = 8;
constexpr std::size_t repeats = 5;
constexpr std::uint64_t seed = 20261229;
constexpr dpo::RewardConfig rewards{0.125, 1.0 / 1024.0};

std::vector<dpo::PreferencePair> make_data(std::size_t n) {
    std::mt19937 engine(seed);
    const auto sample = [&](std::uint32_t bound) {
        return static_cast<std::uint32_t>(engine() % bound);
    };
    std::vector<dpo::PreferencePair> rows;
    rows.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto base = 64 + sample(225);
        const auto longer = base + 8 + sample(57);
        const bool verbose = sample(100) < 78;
        const bool win = sample(100) < (verbose ? 90U : 25U);
        const auto chosen = verbose ? longer : base;
        const auto rejected = verbose ? base : longer;
        const double ref_c = -0.5 * chosen;
        const double ref_r = -0.5 * rejected;
        const auto kind = sample(100);
        const double delta = kind < 5 ? -2.0 : kind < 17 ? 1.0 / 64.0 : 0.25 + sample(4096) / 2048.0;
        rows.push_back({i / 3, chosen, rejected, win ? 4.0 : 2.0, 3.0,
                        ref_c - 1.0 + delta / rewards.beta, ref_r - 1.0, ref_c, ref_r});
    }
    return rows;
}

template<std::size_t N>
double median(std::array<double, N> samples) {
    std::sort(samples.begin(), samples.end());
    return (samples[(N - 1) / 2] + samples[N / 2]) / 2.0;
}

double milliseconds(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void report_bias(const char* stage, const dpo::BiasStats& stats) {
    std::cout << stage << "  n=" << stats.count << "  mean_gap=" << stats.mean_length_diff
              << "  corr_win=" << stats.win_correlation.value()
              << "  corr_preference=" << stats.preference_correlation.value() << '\n';
}

} // namespace

int main() {
    auto input = make_data(1'000'000);
    const dpo::PromptSplitter splitter({seed, 1000, 1000});
    input.resize(splitter.select(dpo::Split::Train, input, input));
    const dpo::MarginFilter margin({0.125, 1.0}, rewards);
    dpo::LengthDebiasFilter length(input.size(), {seed});
    dpo::CurriculumScheduler scheduler(input.size(),
        {dpo::Curriculum::BandedInterleaved, epochs, 64, seed, rewards});
    std::vector<dpo::PreferencePair> work(input.size());
    std::vector<std::size_t> order(input.size());
    std::vector<unsigned char> seen(input.size());
    std::array<double, repeats> filter_ms{}, schedule_ms{}, total_ms{};
    std::array<double, repeats * epochs> epoch_ms{};

    const auto counts = margin.apply(input, work);
    const auto before = dpo::bias_stats(std::span(work).first(counts.kept));
    std::uint64_t fingerprint = 0;
    std::size_t retained = 0;
    for (std::size_t run = 0; run <= repeats; ++run) {
        const auto start = Clock::now();
        const auto selected = margin.apply(input, work);
        auto passing = std::span(work).first(selected.kept);
        retained = length.apply(passing, passing);
        const auto filtered = Clock::now();
        scheduler.prepare(passing.first(retained));
        std::size_t written = 0;
        for (std::size_t e = 0; e < epochs; ++e) {
            const auto begin = Clock::now();
            const auto slice = scheduler.epoch(e, std::span(order).subspan(written));
            written += slice.indices().size();
            if (run != 0) {
                epoch_ms[(run - 1) * epochs + e] = milliseconds(begin, Clock::now());
            }
        }
        const auto end = Clock::now();
        if (run != 0) {
            filter_ms[run - 1] = milliseconds(start, filtered);
            schedule_ms[run - 1] = milliseconds(filtered, end);
            total_ms[run - 1] = milliseconds(start, end);
        }

        if (written != retained || retained < 100'000) {
            throw std::runtime_error("Unexpected schedule size");
        }
        std::fill(seen.begin(), seen.end(), 0);
        std::uint64_t digest = 0;
        for (auto i : std::span(order).first(retained)) {
            if (i >= retained || seen[i] || splitter.assign(work[i].prompt_id) != dpo::Split::Train) {
                throw std::runtime_error("Invalid schedule");
            }
            seen[i] = 1;
            digest = digest * 1000003 + i * 31 + work[i].prompt_id;
        }
        if (run != 0 && digest != fingerprint) {
            throw std::runtime_error("Schedule changed across runs");
        }
        fingerprint = digest;
    }

    const auto after = dpo::bias_stats(std::span(work).first(retained));
    std::cout << std::scientific << std::setprecision(6);
    report_bias("train ", dpo::bias_stats(input));
    report_bias("margin", before);
    report_bias("length", after);
    std::cout << "low_margin=" << counts.low_margin << "  flips=" << counts.suspected_flips
              << "  digest=" << fingerprint << '\n';
    std::cout << std::fixed << std::setprecision(3)
              << "filter_ms=" << median(filter_ms) << "  schedule_ms=" << median(schedule_ms)
              << "  epoch_ms=" << median(epoch_ms) << "  total_ms=" << median(total_ms) << '\n'
              << std::setprecision(0)
              << "input_pairs/sec=" << 1000.0 * static_cast<double>(input.size()) / median(total_ms)
              << "  scheduled_pairs/sec=" << 1000.0 * static_cast<double>(retained) / median(schedule_ms) << '\n';
    return std::abs(before.win_correlation.value()) > 0.4 &&
           std::abs(after.win_correlation.value()) < 0.05 &&
           std::abs(after.mean_length_diff) < 1e-9 ? 0 : 1;
}
