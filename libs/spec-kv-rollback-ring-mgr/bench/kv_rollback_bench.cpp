#include "spec_kv/manager.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using namespace spec_kv;
using Clock = std::chrono::steady_clock;
using Nanoseconds = std::chrono::duration<double, std::nano>;

constexpr std::size_t context = 32 * 1024;
constexpr std::size_t sequences = 64;
constexpr std::size_t page_size = 8;
constexpr std::size_t window_size = 256;
constexpr std::size_t drafts = 16;
constexpr std::size_t batch = drafts + 1;
constexpr std::size_t warmup = 32;
constexpr std::size_t samples = 320;
constexpr std::size_t prefix_pages = context / page_size;
constexpr std::size_t pool = prefix_pages + sequences * ((batch + page_size - 1) / page_size);

struct Payload {
    std::array<std::byte, 512> latent;
    std::array<std::byte, 256> window;
};

void require(bool success) {
    if (!success) {
        std::fputs("Unexpected cache state in benchmark\n", stderr);
        std::exit(EXIT_FAILURE);
    }
}

void run(const char* name, std::size_t keep) {
    Manager mgr({sequences + 1, context + batch, page_size, pool, window_size, drafts,
                 sizeof(Payload::latent), sizeof(Payload::window)});
    std::array<Payload, batch> rows{};
    for (std::size_t i = 0; i < batch; ++i) {
        rows[i].latent.fill(static_cast<std::byte>(i + 1));
        rows[i].window.fill(static_cast<std::byte>(i + 41));
    }
    for (std::size_t i = 0; i < context; ++i) {
        const auto& row = rows[i % batch];
        require(mgr.append(0, {row.latent, row.window}) == Status::ok);
    }
    std::vector<Transaction> transactions;
    transactions.reserve(sequences);
    std::array<double, samples> finish_ns{};
    double total_ns = 0;
    for (std::size_t pass = 0; pass < warmup + samples; ++pass) {
        // Reuse a read-only 32K prefix so every timed batch starts at the same length.
        transactions.clear();
        for (std::size_t id = 1; id <= sequences; ++id) {
            require(mgr.fork_sequence(0, id) == Status::ok);
        }

        const auto begin = Clock::now();
        for (std::size_t id = 1; id <= sequences; ++id) {
            auto& tx = transactions.emplace_back(mgr.begin_spec_verify(id, drafts));
            for (const auto& row : rows) {
                require(tx.append_tentative({row.latent, row.window}) == Status::ok);
            }
        }
        const auto ready = Clock::now();
        for (auto& tx : transactions) {
            const auto result = keep ? tx.commit_accepted(keep - 1) : tx.abort();
            require(result == Status::ok);
        }
        const auto end = Clock::now();

        if (pass >= warmup) {
            finish_ns[pass - warmup] = Nanoseconds(end - ready).count() / sequences;
            total_ns += Nanoseconds(end - begin).count();
        }
        require(mgr.check_invariants());
        const auto expected_pages = prefix_pages + sequences * ((keep + page_size - 1) / page_size);
        require(mgr.pool_stats().allocated_pages == expected_pages);
        for (std::size_t id = 1; id <= sequences; ++id) {
            require(mgr.cursor(id)->seq_len == context + keep);
            require(mgr.clear(id) == Status::ok);
        }
    }
    require(mgr.clear(0) == Status::ok && mgr.check_invariants());
    require(mgr.pool_stats().free_pages == pool);
    std::sort(finish_ns.begin(), finish_ns.end());
    const double million_batches_per_second = 1000.0 * samples * sequences / total_ns;
    std::printf("%-14s %9.2f %9.2f %13.2f %13.2f\n", name, finish_ns[samples / 2],
                finish_ns[samples * 95 / 100], million_batches_per_second * batch,
                million_batches_per_second * static_cast<double>(keep));
}

} // namespace

int main() {
    std::printf("context=%zu sequences=%zu page=%zu window=%zu drafts=%zu warmup=%zu samples=%zu\n",
                context, sequences, page_size, window_size, drafts, warmup, samples);
    std::printf("latent=%zu B window_row=%zu B; finish ns/sequence, full batch throughput\n",
                sizeof(Payload::latent), sizeof(Payload::window));
    std::puts("operation         p50_ns    p95_ns    M rows/sec    M kept/sec");
    run("accept 16", 17);
    run("accept 8", 9);
    run("accept 0", 1);
    run("abort", 0);
}
