// SPDX-License-Identifier: MIT
#include "kld/store.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using namespace kld;
using Clock = std::chrono::steady_clock;
constexpr std::uint32_t vocab = 131072;
constexpr std::size_t batch = 8;

struct Archive {
    std::filesystem::path path = "bench-" + std::to_string(
        Clock::now().time_since_epoch().count()) + ".kld";
    ~Archive() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::vector<Record> benchmark_store(std::size_t rows) {
    Archive archive;
    std::vector<float> teacher(vocab);
    for (std::size_t i = 0; i < vocab; ++i)
        teacher[i] = static_cast<float>(std::sin(i * 0.17) * 4);
    // Measure validation, serialization and I/O. Build the input outside the timer.
    std::vector<Record> chunk(1024, make_record(teacher));
    for (std::uint32_t i = 0; i < chunk.size(); ++i)
        for (auto& e : chunk[i].top) e.token_id = (e.token_id + i) % vocab;

    const auto start = Clock::now();
    Writer writer(archive.path, vocab);
    for (std::size_t i = 0; i < rows; i += chunk.size())
        writer.append(std::span(chunk).first(std::min(rows - i, chunk.size())));
    writer.finish();
    const auto write_time = elapsed(start);
    const double bytes = static_cast<double>(std::filesystem::file_size(archive.path));
    std::vector<Record> output(chunk.size());
    const auto begin_read = Clock::now();
    Reader reader(archive.path);
    if (reader.size() != rows) throw std::runtime_error("unexpected size");
    for (std::size_t i = 0; i < rows; i += output.size())
        reader.read(i, std::span(output).first(std::min(rows - i, output.size())));
    const auto read_time = elapsed(begin_read);
    if (output != chunk || reader.at(rows - 1) != chunk[(rows - 1) % chunk.size()])
        throw std::runtime_error("round trip failed");

    std::cout << "Archive " << rows << " tokens, " << vocab << " labels, "
              << bytes / 1e6 << " MB, " << 4.0 * rows * vocab / bytes << "x compression\n";
    auto report = [rows, bytes](std::string_view op, double seconds) {
        std::cout << op << " " << rows / seconds << " tokens/s, "
                  << bytes / 1e6 / seconds << " MB/s\n";
    };
    report("Write", write_time);
    report("Read ", read_time);
    return reader.slice(rows - batch, batch);
}

void benchmark_kl(std::span<const Record> records, bool compact) {
    const std::size_t width = compact ? top_k + 1 : vocab;
    std::vector<float> z(batch * width);
    std::vector<double> g(z.size());
    for (std::size_t i = 0; i < z.size(); ++i)
        z[i] = static_cast<float>(std::cos(0.031 * i) * 3.0);
    const auto run = [&](Backend backend) {
        const Options options{1.0, Tail::Lumped, backend};
        if (!compact) return distill_batch(records, vocab, z, g, options);
        double loss = 0;
        for (std::size_t i = 0; i < batch; ++i)
            loss += distill_buckets(records[i], vocab, std::span(z).subspan(i * width, width),
                                    std::span(g).subspan(i * width, width), options);
        return loss;
    };
    std::cout << (compact ? "Bucket" : "Dense") << " KL + gradient, batch " << batch
              << " x " << width << '\n';
    const double expected = run(Backend::Scalar);
    const auto reference = g;
    for (auto backend : {Backend::Scalar, Backend::AVX2}) {
        if (backend == Backend::AVX2 && !avx2_available()) {
            std::cout << "  AVX2 unavailable\n";
            continue;
        }
        if (run(backend) != expected || g != reference)
            throw std::runtime_error("backend mismatch");
        const int repeats = compact ? 500 : 1;
        std::array<double, 9> samples{};
        double checksum = 0;
        for (auto& time : samples) {
            const auto start = Clock::now();
            for (int i = 0; i < repeats; ++i)
                checksum += run(backend) + g[static_cast<std::size_t>(i) % g.size()];
            time = elapsed(start) * 1e6 / repeats;
        }
        std::sort(samples.begin(), samples.end());
        std::cout << (backend == Backend::Scalar ? "  Scalar " : "  AVX2   ")
                  << samples[samples.size() / 2] << " us/batch, checksum " << checksum << '\n';
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--million"))
            throw std::invalid_argument("usage: bench_distill_store [--million]");
        std::cout << std::fixed << std::setprecision(2);
        const auto records = benchmark_store(argc == 2 ? 1000000 : 100000);
        benchmark_kl(records, false);
        benchmark_kl(records, true);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
