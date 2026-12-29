#include "internal.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
using namespace vnni_iq;
using Clock = std::chrono::steady_clock;
constexpr unsigned rows = 256;
constexpr unsigned columns = 4096;
constexpr unsigned samples = 9;
constexpr unsigned calls = 12;

void require(Status status) {
    if (status != Status::ok) {
        std::fprintf(stderr, "GEMV error %d\n", static_cast<int>(status));
        std::exit(1);
    }
}

const char* name(Format f) {
    return f == Format::iq1_5 ? "1.5b" : f == Format::iq2 ? "2.0b" : "3.0b";
}

std::string plan(Format f, unsigned m) {
    std::string text;
    while (m) {
        const auto p = next_tile(f, m, rows);
        if (!text.empty()) text += " + ";
        text += "(" + std::to_string(p.row_unroll) + "," + std::to_string(p.token_tile);
        if (p.active_tokens != p.token_tile) text += "[" + std::to_string(p.active_tokens) + "]";
        text += "," + std::to_string(p.live_ymms) + ")";
        m -= p.active_tokens;
    }
    return text;
}

double batch(Format f, const Problem& p, bool control) {
    const auto begin = Clock::now();
    for (unsigned i = 0; i < calls; ++i) {
        if (control) require(detail::forced(f, p, Backend::automatic, 2, 8));
        else require(gemv(f, p));
    }
    return std::chrono::duration<double, std::nano>(Clock::now() - begin).count() / calls;
}

void run(Format f, unsigned max_m) {
    const auto layout = vnni_iq::layout(f, columns);
    std::vector<std::uint8_t> indices(rows * layout.indices_per_row);
    std::vector<std::uint8_t> weights(rows * layout.bytes_per_row);
    std::vector<std::uint8_t> acts(max_m * columns);
    std::uint32_t seed = 531;
    auto next = [&] {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<std::uint8_t>(seed >> 24);
    };
    for (auto& i : indices) i = next() % (f == Format::iq2 ? 4 : 8);
    for (auto& a : acts) a = next();
    require(pack(f, rows, columns, indices, weights));
    for (unsigned m = 1; m <= max_m; ++m) {
        std::vector<std::int32_t> result(rows * m);
        const Problem p{rows, m, columns, weights, acts, result};
        require(gemv(f, p, Backend::scalar));
        const auto reference = result;
        std::array<double, samples> selected{}, forced{};
        const bool compare = m == 8;
        auto measure = [&](bool control) {
            std::fill(result.begin(), result.end(), 0);
            const double ns = batch(f, p, control);
            if (result != reference) std::abort();
            return ns;
        };
        measure(false);
        if (compare) measure(true);
        for (unsigned j = 0; j < samples; ++j) {
            if (compare && j % 2) forced[j] = measure(true);
            selected[j] = measure(false);
            if (compare && j % 2 == 0) forced[j] = measure(true);
        }
        std::sort(selected.begin(), selected.end());
        const auto ns = selected[samples / 2];
        std::printf("%s %3u  %-26s %9.3f %11.2f", name(f), m, plan(f, m).c_str(),
                    weights.size() / ns, ns / 1000);
        if (compare) {
            std::sort(forced.begin(), forced.end());
            const auto naive = forced[samples / 2];
            std::printf("    2x8 (%u YMM) %6.3f GB/s %8.2f us   %.3fx",
                        YmmRegisterBudgetModel::count(f, 2, 8).live(),
                        weights.size() / naive, naive / 1000, naive / ns);
        }
        std::puts("");
    }
}
} // namespace

int main(int argc, char** argv) {
    unsigned max_m = 8;
    if (argc > 1) {
        const std::string arg(argv[1]);
        const auto end = arg.data() + arg.size();
        auto [pos, ec] = std::from_chars(arg.data(), end, max_m);
        if (argc != 2 || ec != std::errc{} || pos != end || max_m < 8 || max_m > 128) {
            std::fputs("Usage: zero_spill_bench [max_M from 8 to 128]\n", stderr);
            return 1;
        }
    }
    const auto backend = vnni_iq::best_backend();
    if (backend == vnni_iq::Backend::scalar) {
        std::fputs("This comparison requires AVX2.\n", stderr);
        return 1;
    }
    std::printf("%s  rows=%u K=%u  median of %u batches of %u calls  packed weights once per GEMV\n",
                backend == vnni_iq::Backend::avx2 ? "AVX2" : "AVX-VNNI", rows, columns, samples, calls);
    std::puts("4[3] is the three-token suffix of the four-token tile");
    std::puts("bits   M  (rows,tokens,live_ymms)         GB/s  latency_us    spilling control and speedup");
    for (auto f : vnni_iq::formats) run(f, max_m);
}
