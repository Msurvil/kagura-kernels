// SPDX-License-Identifier: MIT
#include <lz4_weight/codec.hpp>

#include "weights.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {
using namespace lz4_weight;
using samples::Format;
using Buffer = std::vector<std::uint8_t>;

constexpr std::size_t slab_bytes = 4 * 1024 * 1024;
enum class Path { raw, shuffled, framed };

void check(bool ok) {
    if (!ok) {
        std::cerr << "Benchmark validation failed\n";
        std::exit(EXIT_FAILURE);
    }
}

template<class Operation>
double throughput(Operation op) {
    using Clock = std::chrono::steady_clock;
    std::array<double, 9> times{};
    for (auto& seconds : times) {
        const auto start = Clock::now();
        op();
        seconds = std::chrono::duration<double>(Clock::now() - start).count();
    }
    std::sort(times.begin(), times.end());
    return slab_bytes / 1.0e6 / times[times.size() / 2];
}

void measure(const Buffer& raw, const char* name, std::size_t width, Path path) {
    Buffer temp(slab_bytes), packed(slab_bound(slab_bytes)), restored(slab_bytes);
    std::vector<std::uint32_t> hash(hash_entries);
    const SlabOptions options{static_cast<std::uint8_t>(width), width > 1};
    std::size_t encoded = 0;

    const auto compress = [&] {
        Result result{};
        if (path == Path::framed) {
            result = compress_slab(raw, packed, hash, options, temp);
        } else {
            Input source(raw);
            if (path == Path::shuffled) {
                check(byte_shuffle(raw, temp, width) == ErrorCode::ok);
                source = temp;
            }
            result = compress_block(source, packed, hash);
        }
        check(result.error == ErrorCode::ok);
        encoded = result.bytes_written;
    };

    const auto decompress = [&] {
        const auto block = Input(packed).first(encoded);
        const auto result = path == Path::framed
            ? decompress_slab(block, restored, temp)
            : decompress_block(block, path == Path::shuffled ? Bytes(temp) : Bytes(restored));
        check(result && result.bytes_written == slab_bytes);
        if (path == Path::shuffled)
            check(byte_unshuffle(temp, restored, width) == ErrorCode::ok);
    };

    compress();
    decompress();
    check(restored == raw);
    const auto encode_rate = throughput(compress);
    std::fill(restored.begin(), restored.end(), 0);
    std::fill(temp.begin(), temp.end(), 0);
    const auto decode_rate = throughput(decompress);
    check(restored == raw);
    const char* mode = path == Path::framed ? "slab" : path == Path::shuffled ? "shuffle" : "raw";
    std::cout << std::left << std::setw(7) << name << std::setw(10) << mode << std::right
              << std::setw(9) << encoded << std::fixed << std::setprecision(4)
              << std::setw(10) << static_cast<double>(slab_bytes) / static_cast<double>(encoded)
              << std::setprecision(1) << std::setw(14) << encode_rate
              << std::setw(14) << decode_rate << '\n';
}

} // namespace

int main() {
    std::cout << "4 MiB per slab, median of 9, " << (avx2_available() ? "AVX2" : "Scalar")
              << ", MB/s based on uncompressed bytes\n"
              << "Type   Mode          Bytes     Ratio   Encode MB/s   Decode MB/s\n";
    for (const auto format : {Format::BF16, Format::FP16, Format::FP32, Format::INT8}) {
        const auto data = samples::weights(format, slab_bytes);
        const auto width = samples::width(format);
        const char* name = format == Format::BF16 ? "BF16" : format == Format::FP16 ? "FP16"
                         : format == Format::FP32 ? "FP32" : "INT8";
        measure(data, name, width, Path::raw);
        if (width > 1) measure(data, name, width, Path::shuffled);
        measure(data, name, width, Path::framed);
    }
}
