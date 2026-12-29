#include <qlfr/fold.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <string_view>
#include <vector>

namespace {
constexpr std::size_t rows = 5120;
constexpr std::size_t cols = 2304;
constexpr std::size_t tile = 32;

struct Generator {
    std::uint32_t state;
    std::uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
    float value() {
        return static_cast<float>(static_cast<int>(next() >> 8) - 8388608) * 0x1p-26f;
    }
};

// Generate valid weights directly in packed storage, outside the timer.
void fill_base(qlfr::Format f, std::span<std::uint8_t> data) {
    Generator g{12345};
    const auto width = qlfr::block_bytes(f);
    for (std::size_t p = 0; p < data.size(); p += width) {
        switch (f) {
        case qlfr::Format::mxfp4:
            data[p] = 124;
            for (std::size_t j = 1; j < width; ++j) {
                data[p + j] = static_cast<std::uint8_t>(g.next());
            }
            break;
        case qlfr::Format::mxfp8:
            data[p] = 119;
            for (std::size_t j = 1; j < width; ++j) {
                const auto sign = g.next() & 128;
                data[p + j] = static_cast<std::uint8_t>(sign | (88 + g.next() % 32));
            }
            break;
        case qlfr::Format::q8_0:
            data[p] = 0;
            data[p + 1] = 0x20;
            for (std::size_t j = 2; j < width; ++j) {
                data[p + j] = static_cast<std::uint8_t>(g.next());
            }
            break;
        }
    }
}

bool measure(qlfr::Format format, const char* name, std::size_t rank, int runs) {
    std::vector<std::uint8_t> base(qlfr::encoded_size(format, rows, cols)), out(base.size());
    fill_base(format, base);
    std::vector<float> scratch(qlfr::scratch_elements(rows, cols, tile));
    std::vector<float> a(rank * cols), b(rows * rank);
    Generator g{94267};
    for (auto& x : a) x = g.value();
    for (auto& x : b) x = g.value();
    const qlfr::Adapter adapter{rank, static_cast<float>(rank), b, a};
    const qlfr::Matrix matrix{rows, cols, format, base};
    std::vector<double> times;
    qlfr::Metrics metrics;
    for (int run = 0; run < runs; ++run) {
        const auto start = std::chrono::steady_clock::now();
        const auto result = qlfr::fold(matrix, {&adapter, 1}, {format, out}, scratch, {tile});
        const auto end = std::chrono::steady_clock::now();
        if (!result) return false;
        times.push_back(std::chrono::duration<double>(end - start).count());
        metrics = result.metrics;
    }
    std::sort(times.begin(), times.end());
    const double seconds = (times[(runs - 1) / 2] + times[runs / 2]) / 2;
    std::printf("%-6s %3zu %10.2f %10.2f %10.2f %12.8f\n", name, rank, seconds * 1e3,
                (base.size() + out.size()) * 1e-6 / seconds,
                metrics.peak_scratch_bytes / 1024.0, metrics.cosine);
    std::fflush(stdout);
    return true;
}
} // namespace

int main(int argc, char** argv) {
    int runs = 1;
    if (argc == 2) {
        const std::string_view arg(argv[1]);
        const auto end = arg.data() + arg.size();
        const auto parsed = std::from_chars(arg.data(), end, runs);
        if (parsed.ec != std::errc{} || parsed.ptr != end || runs < 1 || runs > 99) return 2;
    } else if (argc != 1) {
        return 2;
    }
    std::printf("%zux%zu, %zu rows/tile, %s, median of %d\n", rows, cols, tile,
                qlfr::avx2_fma_available() ? "AVX2/FMA" : "scalar", runs);
    std::puts("format   r         ms       MB/s   peak KiB       cosine");
    for (const auto rank : {16u, 32u}) {
        if (!measure(qlfr::Format::mxfp4, "MXFP4", rank, runs) ||
            !measure(qlfr::Format::mxfp8, "MXFP8", rank, runs) ||
            !measure(qlfr::Format::q8_0, "Q8_0", rank, runs)) return 1;
    }
}
