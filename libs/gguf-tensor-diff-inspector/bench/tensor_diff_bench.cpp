#include "ggdiff/compare.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {

using Clock = std::chrono::steady_clock;
using Path = std::filesystem::path;
using u64 = std::uint64_t;
constexpr unsigned layers = 64;
constexpr unsigned cols = 1024;
constexpr unsigned rows = 1024;

struct Scratch {
    Path path;
    Scratch() {
        for (unsigned attempt = 0; attempt < 100; ++attempt) {
            path = std::filesystem::temp_directory_path() /
                ("ggdiff-bench-" + std::to_string(Clock::now().time_since_epoch().count()));
            if (std::filesystem::create_directory(path)) return;
        }
        throw std::runtime_error("cannot create benchmark directory");
    }
    ~Scratch() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void little(std::ostream& out, u64 value, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i) {
        out.put(static_cast<char>(value & 255));
        value >>= 8;
    }
}

std::string layer(unsigned i) {
    return "block." + std::to_string(i) + ".weight";
}

void generate(const Path& path, bool gguf, bool sparse) {
    const unsigned height = sparse ? rows * 16 : rows;
    const u64 stride = u64{height} * cols / 32 * (gguf ? 34 : 64);
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    if (gguf) {
        out << "GGUF";
        little(out, 3, 4);
        little(out, layers, 8);
        little(out, 0, 8);
        for (unsigned i = 0; i < layers; ++i) {
            const auto name = layer(i);
            little(out, name.size(), 8);
            out << name;
            little(out, 2, 4);
            little(out, cols, 8);
            little(out, height, 8);
            little(out, 8, 4);
            little(out, i * stride, 8);
        }
        while (static_cast<std::streamoff>(out.tellp()) % 32) out.put(0);
    } else {
        std::ostringstream json;
        json << '{';
        for (unsigned i = 0; i < layers; ++i) {
            if (i) json << ',';
            json << '"' << layer(i) << "\":{\"dtype\":\"BF16\",\"shape\":[" << height << ',' << cols
                 << "],\"data_offsets\":[" << i * stride << ',' << (i + 1) * stride << "]}";
        }
        json << '}';
        auto header = json.str();
        while (header.size() % 8) header.push_back(' ');
        little(out, header.size(), 8);
        out << header;
    }
    if (sparse) {
        const auto base = static_cast<u64>(out.tellp());
        out.close();
        std::filesystem::resize_file(path, base + layers * stride);
        return;
    }
    // Repeat a 32-row slab. Five layers have a known 0.125 shift.
    for (unsigned i = 0; i < layers; ++i) {
        std::ostringstream slab;
        for (unsigned block = 0; block < cols; ++block) {
            if (gguf) little(slab, 0x3000, 2);
            for (int lane = 0; lane < 32; ++lane) {
                const int v = lane - 16;
                if (gguf) slab.put(static_cast<char>(v + (i % 13 == 0)));
                else little(slab, std::bit_cast<std::uint32_t>(v * 0.125f) >> 16, 2);
            }
        }
        const auto chunk = slab.str();
        for (unsigned j = 0; j < height / 32; ++j) out << chunk;
    }
    out.close();
}

void measure(const Path& a, const Path& b, bool sparse, unsigned budget) {
    std::array<double, 15> times{};
    u64 bytes = 0;
    for (std::size_t trial = 0; trial <= times.size(); ++trial) {
        const auto start = Clock::now();
        ggdiff::Archive reference(a), quantized(b);
        const auto report = ggdiff::compare(reference, quantized, {{budget, 123}, {}});
        const auto stop = Clock::now();
        if (trial) times[trial - 1] = std::chrono::duration<double, std::milli>(stop - start).count();
        bytes = 0;
        if (!report.passed() || report.counts[4] != layers || report.top.size() != (sparse ? 0 : 5))
            throw std::runtime_error("unexpected benchmark diff");
        for (const auto& d : report.tensors) {
            if (d.metrics->samples != budget || (d.metrics->rmse != 0 && d.metrics->rmse != 0.125))
                throw std::runtime_error("unexpected benchmark metrics");
            bytes += d.metrics->bytes_read;
        }
    }
    std::sort(times.begin(), times.end());
    const double ms = times[times.size() / 2];
    std::cout << std::fixed << std::setprecision(3)
              << "tensors=" << layers << " samples/tensor=" << budget
              << " sampled_bytes=" << bytes << " median_ms=" << ms
              << " sampled_MB/s=" << bytes / (1000. * ms) << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        const bool sparse = argc == 2 && std::string_view(argv[1]) == "--sparse";
        if (argc != 1 && !sparse) throw std::runtime_error("usage: tensor_diff_bench [--sparse]");
        Scratch temp;
        const auto a = temp.path / "reference.safetensors";
        const auto b = temp.path / "quantized.gguf";
        generate(a, false, sparse);
        generate(b, true, sparse);
        std::cout << (sparse ? "Sparse" : "Dense") << " BF16 vs Q8_0, archive_bytes="
                  << std::filesystem::file_size(a) + std::filesystem::file_size(b)
                  << ", seed=123, 1 warmup + 15 timed comparisons\n";
        for (unsigned budget : {1024, 4096}) measure(a, b, sparse, budget);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
