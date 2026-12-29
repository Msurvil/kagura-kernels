#include "tk64/archive.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
constexpr std::size_t vocab = 131072;
constexpr std::size_t rows = 64;
constexpr std::size_t extractions = rows * 4;
constexpr std::size_t records = 65536;

struct TempArchive {
    fs::path dir = fs::temp_directory_path() /
        ("tk64-bench-" + std::to_string(Clock::now().time_since_epoch().count()));
    fs::path path = dir / "sample.tk64";
    TempArchive() {
        if (!fs::create_directory(dir)) throw std::runtime_error("temporary path in use");
    }
    ~TempArchive() {
        std::error_code error;
        fs::remove(path, error);
        fs::remove(dir, error);
    }
};

std::vector<float> make_input() {
    std::vector<float> logits(vocab * rows);
    std::uint32_t state = 0x76a4c832;
    for (float& score : logits) {
        // Twelve uniform draws give a bell-shaped distribution of FP32 logits.
        int sum = 0;
        for (int i = 0; i < 12; ++i) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            sum += static_cast<int>(state >> 16);
        }
        score = static_cast<float>(sum - 393210) * (3.0f / 65536);
    }
    return logits;
}

template<class Fn>
double median_seconds(Fn run) {
    std::array<double, 5> times{};
    for (auto& t : times) {
        const auto start = Clock::now();
        run();
        t = std::chrono::duration<double>(Clock::now() - start).count();
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

} // namespace

int main() try {
    const auto input = make_input();
    std::array<tk64::Top64, rows> samples;
    std::uint64_t digest = 0;
    const auto extract = median_seconds([&] {
        for (std::size_t i = 0; i < extractions; ++i) {
            auto& s = samples[i % rows];
            s = tk64::extract_top64(std::span(input).subspan(i % rows * vocab, vocab));
            digest += s.ids[0];
        }
    });

    TempArchive file;
    const auto write = median_seconds([&] {
        tk64::Top64Writer writer(file.path);
        for (std::size_t i = 0; i < records; ++i) writer.append(samples[i % rows]);
        writer.finish();
    });
    const double bytes = static_cast<double>(fs::file_size(file.path));
    const auto read = median_seconds([&] {
        tk64::Top64Reader reader(file.path);
        if (reader.size() != records) throw std::runtime_error("wrong record count");
        tk64::Top64 sample;
        while (reader.next(sample)) digest += sample.ids[0];
    });

    const double per_sample = bytes / records;
    constexpr double sparse_bytes = tk64::k * 8 + 4 + 16;
    std::cout << std::fixed << std::setprecision(2)
              << "V=" << vocab << "  selector=" << (tk64::avx2_available() ? "AVX2" : "scalar")
              << "  records=" << records << "  median of 5\n"
              << "Extraction     " << extractions / extract << " samples/s   "
              << extract * 1e6 / extractions << " us/sample\n"
              << "Archive        " << per_sample << " bytes/sample   "
              << sparse_bytes / per_sample << "x sparse   "
              << vocab * sizeof(float) / per_sample << "x dense\n"
              << "Write + close  " << bytes / write / 1e6 << " MB/s\n"
              << "Map + decode   " << bytes / read / 1e6 << " MB/s\n"
              << "Digest         " << digest << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
