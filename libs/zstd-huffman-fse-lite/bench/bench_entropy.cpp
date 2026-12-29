// SPDX-License-Identifier: MIT
#include "../support/data.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
using Clock = std::chrono::steady_clock;

template<class Operation>
double median_speed(std::size_t bytes, Operation operation) {
    std::array<double, 7> times{};
    for (auto& seconds : times) {
        const auto start = Clock::now();
        operation();
        seconds = std::chrono::duration<double>(Clock::now() - start).count();
    }
    std::sort(times.begin(), times.end());
    return static_cast<double>(bytes) / 1e6 / times[times.size() / 2];
}

template<class Codec>
void measure(const char* name, const char* method, const zhl::Bytes& data, Codec codec) {
    auto frame = codec.encode(data);
    auto output = Codec::decode(frame);
    if (output != data) throw std::runtime_error("warm-up mismatch");

    const double encode = median_speed(data.size(), [&] { frame = codec.encode(data); });
    const double decode = median_speed(data.size(), [&] { output = Codec::decode(frame); });
    if (output != data) throw std::runtime_error("benchmark mismatch");

    std::cout << std::left << std::setw(12) << name << std::setw(10) << method
              << std::right << std::fixed << std::setprecision(4)
              << std::setw(10) << samples::entropy(data) << std::setw(13) << samples::rate(frame, data)
              << std::setprecision(1) << std::setw(14) << encode << std::setw(14) << decode << '\n';
}

void run(const char* name, const zhl::Bytes& data) {
    measure(name, "Huffman", data, zhl::HuffmanCodec{});
    measure(name, "tANS", data, zhl::TansCodec{});
}
} // namespace

int main() {
    std::cout << "1 MiB blocks, median of 7 runs, MB/s in uncompressed decimal megabytes\n"
              << "Input       Codec      H (b/sym)  Frame b/sym   Encode MB/s   Decode MB/s\n";
    run("Weights", samples::weights(samples::mib));
    run("Text", samples::text(samples::mib));
}
