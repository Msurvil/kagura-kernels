// SPDX-License-Identifier: MIT
#include "../examples/storage.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <iterator>

namespace {

using namespace chunked_prefill_mask;
using std::int32_t;
using std::size_t;

struct Request {
    int32_t cached;
    int32_t weight; // Percentage of prefill tokens, zero for single-token decode.
    int32_t prefix;
    int32_t window;
};

constexpr Request requests[]{
    {128, 37, 0, 0},    {1535, 0, 0, 512}, {0, 19, 128, 0},  {512, 5, 0, 256},
    {2047, 0, 0, 0},    {0, 13, 0, 0},     {80, 3, 96, 0},   {768, 0, 0, 0},
    {1024, 11, 0, 512}, {64, 8, 0, 0},     {4095, 0, 0, 256}, {256, 4, 0, 0}
};

void run(int32_t tokens, size_t side) {
    constexpr int32_t page_size = 16;
    constexpr size_t n = std::size(requests);
    std::array<std::vector<int32_t>, n> pages;
    std::array<Sequence, n> sequences{};
    std::array<DocumentStart, 2> docs{};
    int32_t next_page = 0;
    int32_t remaining = tokens;
    for (size_t i = 0; i < n; ++i) {
        const auto [cached, weight, prefix, window] = requests[i];
        const int32_t chunk = i + 1 == n ? remaining :
                              (weight == 0 ? 1 : (tokens - 4) * weight / 100);
        remaining -= chunk;
        const auto page_count = (cached + chunk + page_size - 1) / page_size;
        for (int32_t j = page_count; j > 0; --j) {
            pages[i].push_back(next_page + j - 1);
        }
        next_page += page_count;
        sequences[i] = {cached, chunk, static_cast<int32_t>(i), prefix, window, pages[i]};
        if (i == 5) {
            docs = {{{chunk / 3, 100}, {2 * chunk / 3, 101}}};
            sequences[i].document_starts = docs;
        }
    }

    const Batch batch{sequences, page_size, {side, side}};
    const auto [status, l] = measure(batch);
    if (status != Status::ok || l.total_q != static_cast<size_t>(tokens)) std::abort();
    example::Storage storage(l);
    const auto buffers = storage.buffers();
    const auto once = [&] {
        if (build(batch, buffers).status != Status::ok) std::abort();
    };
    for (int i = 0; i < 5; ++i) once();
    std::array<double, 9> samples{};
    const auto iterations = 524288 / tokens;
    for (double& sample : samples) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) once();
        const std::chrono::duration<double, std::micro> elapsed =
            std::chrono::steady_clock::now() - start;
        sample = elapsed.count() / iterations;
    }
    std::sort(samples.begin(), samples.end());
    size_t skipped = 0;
    size_t full = 0;
    for (auto tile : storage.tiles) {
        skipped += tile.kind == TileKind::SKIP_ALL_MASKED;
        full += tile.kind == TileKind::FULL_UNMASKED;
    }
    if (skipped + full + l.partial_tiles != l.tile_count) std::abort();
    std::cout << std::setw(7) << l.total_q << std::setw(8) << l.total_k << std::setw(6) << side
              << std::setw(10) << skipped << std::setw(9) << full << std::setw(10) << l.partial_tiles
              << std::fixed << std::setprecision(2)
              << std::setw(9) << 100.0 * static_cast<double>(skipped) / static_cast<double>(l.tile_count)
              << std::setw(12) << samples[samples.size() / 2] << '\n';
}

} // namespace

int main() {
    std::cout << "Packed metadata + square tile masks, median of 9 samples, 12 sequences, 16-token pages\n"
              << "      Q       K  side      skip     full   partial    skip%    us/batch\n";
    for (size_t side : {64U, 16U}) {
        for (int32_t tokens : {2048, 4096, 8192, 16384}) run(tokens, side);
    }
}
