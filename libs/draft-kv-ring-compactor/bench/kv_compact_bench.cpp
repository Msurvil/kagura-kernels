#include "draft_kv/ring.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr std::size_t warmup_rounds = 32;
constexpr std::size_t rounds = 128;
constexpr std::size_t batches = 7;

void require(draft_kv::status result) {
    if (result != draft_kv::status::ok) {
        std::fprintf(stderr, "unexpected ring status %d\n", static_cast<int>(result));
        std::abort();
    }
}

void measure(draft_kv::format type, const char* name, std::size_t w, std::size_t d,
             std::size_t tree) {
    using clock_type = std::chrono::steady_clock;
    draft_kv::ring ring(w, d, type, tree);
    const auto bytes = ring.row_bytes();
    std::vector<std::byte> data(2 * tree * bytes);
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<std::byte>((i + 17 * (i / bytes)) % 256);
    }
    const auto input = [&](std::size_t i) {
        const auto pair = std::span<const std::byte>(data).subspan(2 * i * bytes, 2 * bytes);
        return draft_kv::kv_row{pair.first(bytes), pair.last(bytes)};
    };
    for (std::size_t i = 0; i < w; ++i) {
        require(ring.append(input(i % tree)));
    }

    // A swap forces one cycle. The remaining sources are every other draft
    // slot, so the end of the branch also depends on rejected destinations.
    const auto accepted = (tree + 1) / 2;
    std::array<std::size_t, 32> slots{};
    const auto path = std::span(slots).first(accepted);
    const auto round = [&] {
        require(ring.begin_draft());
        const auto first = ring.next_slot();
        for (std::size_t i = 0; i < tree; ++i) {
            require(ring.append(input(i)));
        }
        path[0] = (first + 1) % w;
        path[1] = first;
        for (std::size_t i = 2; i < accepted; ++i) {
            path[i] = (first + 2 * i) % w;
        }
        const auto start = clock_type::now();
        const auto result = ring.compact_accepted_branch(path);
        const auto stop = clock_type::now();
        require(result);
        return stop - start;
    };
    for (std::size_t i = 0; i < warmup_rounds; ++i) {
        round();
    }
    std::array<double, batches> samples{};
    for (auto& sample : samples) {
        clock_type::duration elapsed{};
        for (std::size_t i = 0; i < rounds; ++i) {
            elapsed += round();
        }
        sample = std::chrono::duration<double, std::micro>(elapsed).count() / rounds;
    }
    std::sort(samples.begin(), samples.end());
    const double us = samples[batches / 2];

    const auto last = ring.row((ring.next_slot() + w - 1) % w);
    const auto expected = input(2 * (accepted - 1));
    if (last.key.size() != bytes || last.value.size() != bytes ||
        std::memcmp(last.key.data(), expected.key.data(), bytes) != 0 ||
        std::memcmp(last.value.data(), expected.value.data(), bytes) != 0) {
        std::fprintf(stderr, "benchmark output mismatch\n");
        std::abort();
    }
    // A + 1 branch copies, plus tree - A undo copies. Count writes once.
    const auto payload = static_cast<double>(2 * bytes * (tree + 1));
    const auto gib_s = payload * 1e6 / us / 1073741824.0;
    std::printf("%s,%zu,%zu,%zu,%zu,%.3f,%.2f\n", name, w, d, tree, accepted, us, gib_s);
}

} // namespace

int main() {
    using draft_kv::format;
    std::fprintf(stderr, "copier=%s warmup=%zu batches=%zu rounds_per_batch=%zu\n",
                 draft_kv::avx2_enabled() ? "AVX2" : "memcpy",
                 warmup_rounds, batches, rounds);
    std::puts("format,W,D,tree_size,accepted,us_per_round,GiB_per_s");
    for (const auto type : {format::fp16, format::bf16, format::fp32}) {
        const auto* name = type == format::fp16 ? "fp16" : type == format::bf16 ? "bf16" : "fp32";
        for (const auto w : {256U, 512U, 1024U}) {
            for (const auto d : {512U, 1024U, 2048U}) {
                for (const auto tree : {5U, 8U, 16U, 32U}) {
                    measure(type, name, w, d, tree);
                }
            }
        }
    }
}
