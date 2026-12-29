#include <stgguf/pipeline.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#ifdef __linux__
#include <sys/resource.h>
#endif

namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
constexpr std::size_t shard_count = 3, tensors = 4, tensor_bytes = 4 * 1024 * 1024;
constexpr unsigned iterations = 3;

struct Archive {
    fs::path dir;
    std::array<fs::path, shard_count> shards;

    Archive() {
        dir = fs::temp_directory_path() /
              ("stgguf-bench-" + std::to_string(Clock::now().time_since_epoch().count()));
        if (!fs::create_directory(dir)) throw std::runtime_error("benchmark directory exists");
    }

    ~Archive() {
        std::error_code ignored;
        fs::remove_all(dir, ignored);
    }

    void generate() {
        std::array<char, 65536> chunk;
        std::uint32_t state = 73;
        for (std::size_t j = 0; j < chunk.size(); j += 4) {
            state = state * 1664525u + 1013904223u;
            float f = static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
            auto bits = std::bit_cast<std::uint32_t>(f);
            for (unsigned b = 0; b < 4; ++b) chunk[j + b] = static_cast<char>(bits >> (8 * b));
        }
        for (unsigned s = 0; s < shard_count; ++s) {
            shards[s] = dir / (std::to_string(s) + ".safetensors");
            std::ofstream file(shards[s], std::ios::binary);
            std::string header = "{";
            for (unsigned t = 0; t < tensors; ++t) {
                if (t) header += ',';
                header += "\"weight." + std::to_string(s * tensors + t) +
                    "\":{\"dtype\":\"F32\",\"shape\":[1024,1024],\"data_offsets\":[" +
                    std::to_string(t * tensor_bytes) + "," + std::to_string((t + 1) * tensor_bytes) + "]}";
            }
            header += '}';
            header.append((8 - header.size() % 8) % 8, ' ');
            for (unsigned b = 0; b < 8; ++b)
                file.put(static_cast<char>(std::uint64_t{header.size()} >> (8 * b)));
            file << header;
            for (std::size_t i = 0; i < tensors * tensor_bytes / chunk.size(); ++i)
                file.write(chunk.data(), static_cast<std::streamsize>(chunk.size()));
            file.close();
            if (!file) throw std::runtime_error("generating input failed");
        }
    }
};

void measure(const Archive& archive, stgguf::Target target, std::string_view label) {
    const auto output = archive.dir / "weights.gguf";
    std::array<double, iterations> elapsed;
    stgguf::Result result;
    double total = 0;
    for (auto& time : elapsed) {
        auto start = Clock::now();
        result = stgguf::convert(archive.shards, output, {target});
        time = std::chrono::duration<double>(Clock::now() - start).count();
        if (!result.complete || result.source_bytes != shard_count * tensors * tensor_bytes ||
            result.peak_buffer_bytes > stgguf::memory_limit) throw std::runtime_error("invalid benchmark result");
        total += time;
    }
    std::sort(elapsed.begin(), elapsed.end());
    std::cout << std::fixed << std::setprecision(2) << "target=" << label
              << " MB/s=" << static_cast<double>(result.source_bytes) * iterations / (1e6 * total)
              << " median_ms=" << elapsed[iterations / 2] * 1000
              << " peak_buffer_bytes=" << result.peak_buffer_bytes;
#ifdef __linux__
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0)
        std::cout << " process_peak_rss_KiB=" << usage.ru_maxrss;
#endif
    std::cout << '\n';
}
} // namespace

int main() {
    try {
        Archive archive;
        archive.generate();
        std::cout << "shards=" << shard_count << " tensors=" << tensors * shard_count
                  << " source_bytes=" << shard_count * tensors * tensor_bytes
                  << " trials=" << iterations << '\n';
        measure(archive, stgguf::Target::preserve, "preserve");
        measure(archive, stgguf::Target::f16, "f16");
        measure(archive, stgguf::Target::q8_0, "q8_0");
        measure(archive, stgguf::Target::mxfp8, "mxfp8");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
