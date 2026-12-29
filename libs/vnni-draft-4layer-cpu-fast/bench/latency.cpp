#include "fixture.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace {
using namespace vnni_draft;

std::size_t number(std::string_view arg) {
    std::size_t result{};
    const auto [end, ec] = std::from_chars(arg.data(), arg.data() + arg.size(), result);
    if (ec != std::errc{} || end != arg.data() + arg.size())
        throw std::invalid_argument("expected unsigned integer");
    return result;
}

const char* name(Backend backend) {
    if (backend == Backend::avx_vnni) return "AVX-VNNI";
    if (backend == Backend::avx2) return "AVX2";
    return "scalar";
}

void measure(std::size_t h, std::size_t threads, std::size_t trials, std::size_t shortlist) {
    using Clock = std::chrono::steady_clock;
    Model model({h, h / 2, 4, 64, 8192, 64});
    fixture::fill(model);
    Session session(model, Config{threads});
    std::vector<std::uint32_t> ids(shortlist);
    for (std::size_t i = 0; i < ids.size(); ++i)
        ids[i] = static_cast<std::uint32_t>(i * model.shape.vocabulary / ids.size());
    const Selection selection{8, ids};
    std::vector<double> ms(trials);
    std::uint64_t checksum = 0;
    for (std::size_t i = 0; i < trials + 2; ++i) {
        session.rewind();
        const auto start = Clock::now();
        const Draft result = session.draft(17, 4, 0.0f, selection);
        const auto end = Clock::now();
        if (result.count != 4) throw std::runtime_error("unexpected draft length");
        if (i >= 2) ms[i - 2] = std::chrono::duration<double, std::milli>(end - start).count();
        for (const auto& step : result.steps) {
            if (!step.count) break;
            checksum = checksum * 131 + step.best[0].token;
        }
    }
    std::sort(ms.begin(), ms.end());
    const auto median = (ms[(trials - 1) / 2] + ms[trials / 2]) / 2;
    std::cout << name(session.backend()) << " H=" << h << " rows="
              << (shortlist ? shortlist : model.shape.vocabulary)
              << " threads=" << threads << std::fixed << std::setprecision(3)
              << " ms/step=" << median / 4 << " median_4_ms=" << median
              << " p95_4_ms=" << ms[trials - 1 - trials / 20]
              << " checksum=" << checksum << std::endl;
}
} // namespace

int main(int argc, char** argv) {
    try {
        const auto threads = argc > 1 ? number(argv[1]) : 20;
        const auto trials = argc > 2 ? number(argv[2]) : 11;
        const auto width = argc > 3 ? number(argv[3]) : 0;
        const auto shortlist = argc > 4 ? number(argv[4]) : 0;
        if (argc > 5 || !threads || threads > 256 || !trials || trials > 100000 ||
            (width && (width < 2048 || width > 5120)) ||
            (shortlist && (shortlist < 8 || shortlist > 8192)))
            throw std::invalid_argument("usage: draft_bench [threads] [trials] [H|0] [head_rows|0]");
        std::cout << "hardware_threads=" << std::thread::hardware_concurrency()
                  << " trials=" << trials << " warmups=2\n";
        if (width) measure(width, threads, trials, shortlist);
        else for (auto h : {2048, 4096, 5120}) measure(h, threads, trials, shortlist);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
