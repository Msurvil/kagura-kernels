#include "ngram/reader.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {

using namespace ngram;
using Clock = std::chrono::steady_clock;
constexpr std::size_t rows = 65536;
constexpr std::size_t dimension = 384;
constexpr std::size_t batch_size = 1024;
constexpr std::size_t batch_count = 32;
constexpr int planning_rounds = 32;
constexpr int decoding_rounds = 8;
using Batch = std::array<RowId, batch_size>;

std::vector<Batch> make_batches() {
    std::mt19937 rng(41837);
    std::vector<Batch> batches(batch_count);
    for (auto& ids : batches) {
        for (std::size_t i = 0; i < ids.size(); i += 8) {
            const RowId base = rng() % (rows - 5);
            for (std::size_t j = 0; j < 8; ++j) {
                ids[i + j] = base + j % 6;
            }
        }
        for (std::size_t n = ids.size(); n > 1; --n) {
            std::swap(ids[n - 1], ids[rng() % n]);
        }
    }
    return batches;
}

void measure(std::span<const Batch> batches, const BlockFile& codes, const BlockFile& scales,
             std::uint64_t gap) {
    const SeparateScaleLayout layout(rows, dimension);
    CoalescedReadPlanner planner(layout, batch_size);
    std::size_t unique = 0, extents = 0;
    std::uint64_t read_bytes = 0, capacity = 0;
    for (const auto& ids : batches) {
        const auto& plan = planner.plan(ids, gap);
        unique += plan.rows().size();
        capacity = std::max(capacity, plan.max_extent_bytes());
        for (auto tensor : {Tensor::codes, Tensor::scales}) {
            extents += plan.extents(tensor).size();
            for (const auto& extent : plan.extents(tensor)) {
                read_bytes += extent.bytes.size;
            }
        }
    }

    std::uint64_t digest = 0;
    const auto start = Clock::now();
    for (int round = 0; round < planning_rounds; ++round) {
        for (const auto& ids : batches) {
            const auto& plan = planner.plan(ids, gap);
            digest += plan.rows().size() + plan.destinations().back();
        }
    }
    const auto planning = std::chrono::duration<double, std::micro>(Clock::now() - start);

    TableIoReader reader(layout, {codes}, {scales}, batch_size, capacity);
    std::vector<float> output(batch_size * dimension);
    std::chrono::duration<double> decoding{};
    for (const auto& ids : batches) {
        const auto& plan = planner.plan(ids, gap);
        reader.read_decoded(plan, output);
        const auto before = Clock::now();
        for (int round = 0; round < decoding_rounds; ++round) {
            reader.read_decoded(plan, output);
            digest += std::bit_cast<std::uint32_t>(output[round * dimension]);
        }
        decoding += Clock::now() - before;
    }
    const double baseline = 2.0 * unique;
    const double mb = static_cast<double>(batches.size() * decoding_rounds * output.size()
                                          * sizeof(float)) / 1e6;
    std::cout << "gap_bytes=" << gap << " unique_rows/batch=" << unique / double(batches.size())
              << " extents/batch=" << extents / double(batches.size())
              << " reduction=" << baseline / extents << "x"
              << " saved=" << 100.0 * (1.0 - extents / baseline) << "%"
              << " read_MiB/batch=" << read_bytes / (1048576.0 * batches.size())
              << " plan_us/batch=" << planning.count() / (batches.size() * planning_rounds)
              << " decoded_MB/s=" << mb / decoding.count()
              << " digest=" << digest << '\n';
}

} // namespace

int main() {
    const ngram::SeparateScaleLayout layout(rows, dimension);
    std::vector<ngram::Byte> codes(layout.file_bytes(ngram::Tensor::codes));
    std::vector<ngram::Byte> scales(layout.file_bytes(ngram::Tensor::scales));
    std::mt19937 rng(7307);
    for (auto& code : codes) {
        code = static_cast<ngram::Byte>(rng() >> 24);
    }
    for (auto& scale : scales) {
        scale = static_cast<ngram::Byte>(119 + rng() % 17);
    }
    const ngram::MemoryBlockFile code_file(codes), scale_file(scales);
    const auto batches = make_batches();
    std::cout << std::fixed << std::setprecision(2) << "memory V=" << rows << " D=" << dimension
              << " batch=" << batch_size << " batches=" << batch_count << '\n';
    for (auto gap : {0, 8192}) {
        measure(batches, code_file, scale_file, gap);
    }
}
