#include "streamcopy/copier.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace streamcopy;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
constexpr std::size_t mib = 1024 * 1024;

struct Scratch {
    fs::path path;
    Scratch(const fs::path& root, const char* role) {
        const auto stamp = Clock::now().time_since_epoch().count();
        path = root / ("copier-bench-" + std::string(role) + std::to_string(stamp));
        if (!fs::create_directory(path)) throw std::runtime_error("cannot create scratch directory");
    }
    ~Scratch() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

unsigned number(std::string_view text, unsigned limit) {
    unsigned result = 0;
    const auto end = text.data() + text.size();
    auto [next, error] = std::from_chars(text.data(), end, result);
    if (next != end || error != std::errc{} || result == 0 || result > limit)
        throw std::invalid_argument("invalid benchmark parameter");
    return result;
}

template<class Run>
double median_ms(unsigned runs, Run run) {
    std::vector<double> samples;
    samples.reserve(runs);
    for (unsigned i = 0; i < runs; ++i) {
        const auto start = Clock::now();
        run();
        const auto duration = Clock::now() - start;
        samples.push_back(std::chrono::duration<double, std::milli>(duration).count());
    }
    std::sort(samples.begin(), samples.end());
    return (samples[(runs - 1) / 2] + samples[runs / 2]) / 2;
}

void report(unsigned size_mib, unsigned buffer_kib, double ms) {
    const auto rate = double(size_mib) * mib / (ms * 1000);
    std::cout << (buffer_kib ? "copy+sha256" : "sha256-ram ") << std::setw(12) << buffer_kib
              << std::setw(15) << rate << std::setw(15) << ms << '\n';
}
} // namespace

int main(int argc, char** argv) try {
    if (argc > 5)
        throw std::invalid_argument("usage: copier_bench [MiB [runs [source_dir [dest_dir]]]]");
    const unsigned size_mib = argc > 1 ? number(argv[1], 1048576) : 128;
    const unsigned runs = argc > 2 ? number(argv[2], 101) : 3;
    Scratch source_dir(argc > 3 ? fs::path(argv[3]) : fs::current_path(), "input");
    Scratch destination_dir(argc > 4 ? fs::path(argv[4]) : fs::current_path(), "output");
    const auto source = source_dir.path / "archive.bin";
    const auto destination = destination_dir.path / "copy.bin";

    std::vector<std::byte> block(mib);
    std::uint32_t x = 0x5918fda2;
    for (auto& value : block) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        value = std::byte(x >> 24);
    }
    auto mark_block = [&](unsigned i) {
        for (unsigned j = 0; j < 4; ++j) block[j] = std::byte(i >> (8 * j));
    };
    std::ofstream out(source, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    for (unsigned i = 0; i < size_mib; ++i) {
        mark_block(i);
        out.write(reinterpret_cast<const char*>(block.data()), mib);
    }
    out.close();

    std::cout << std::fixed << std::setprecision(2) << size_mib << " MiB, median of " << runs
              << " runs, four buffers, 64 MiB checkpoints\n"
              << "mode         buffer KiB           MB/s       total ms\n";
    Digest expected{};
    const double hash_ms = median_ms(runs, [&] {
        Sha256 hash;
        for (unsigned i = 0; i < size_mib; ++i) {
            mark_block(i);
            hash.update(block);
        }
        expected = hash.digest();
    });
    report(size_mib, 0, hash_ms);
    for (unsigned kib = 256; kib <= 8192; kib *= 2) {
        Options options;
        options.buffer_size = kib * 1024;
        options.expected_sha256 = expected;
        const StreamCopier copier(options);
        const double ms = median_ms(runs, [&] {
            const auto result = copier.copy(source, destination);
            if (!result.published || result.resumed_from != 0)
                throw std::runtime_error("unexpected benchmark state");
        });
        report(size_mib, kib, ms);
    }
    std::cout << "sha256 " << hex(expected) << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
