#include <prefill/radix_prefix_cache.hpp>

#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>

namespace {

using Clock = std::chrono::steady_clock;
using Sequence = std::vector<prefill::Token>;
constexpr std::size_t requests = 10000;
constexpr std::size_t width = 64;
constexpr std::size_t base = 80;
constexpr std::size_t turn = 16;
constexpr std::size_t max_length = base + 8 * turn;

struct Scratch {
    std::filesystem::path dir;
    explicit Scratch(const std::filesystem::path& parent) {
        const auto stamp = Clock::now().time_since_epoch().count();
        dir = parent / ("prefill-bench-" + std::to_string(stamp));
        if (!std::filesystem::create_directory(dir))
            throw std::runtime_error("benchmark scratch directory already exists");
    }
    ~Scratch() {
        std::error_code error;
        std::filesystem::remove_all(dir, error);
    }
};

std::vector<Sequence> workload(std::size_t sessions) {
    std::mt19937 rng(314159);
    std::vector<Sequence> histories(sessions);
    for (std::size_t i = 0; i < sessions; ++i) {
        auto& seq = histories[i];
        // Shared system prompt, four role branches, then session-specific text.
        seq.insert(seq.end(), 48, 1);
        seq.insert(seq.end(), 16, static_cast<prefill::Token>(2 + i % 4));
        seq.insert(seq.end(), 16, static_cast<prefill::Token>(6 + i));
    }
    std::vector<Sequence> trace;
    trace.reserve(requests);
    for (std::size_t i = 0; i < requests; ++i) {
        auto& seq = histories[rng() % sessions];
        if (seq.size() == max_length) seq.resize(base);
        if (seq.size() > base && rng() % 5 == 0) seq.resize(seq.size() - turn);
        for (std::size_t j = 0; j < turn; ++j) seq.push_back(static_cast<prefill::Token>(rng()));
        trace.push_back(seq);
    }
    return trace;
}

void run(const std::filesystem::path& path, std::size_t sessions) {
    const auto trace = workload(sessions);
    prefill::RadixPrefixCache cache({2048, 6144, path, width});
    std::vector<std::byte> payload(max_length * width);
    for (std::size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<std::byte>(i % 256);

    Clock::duration matching{}, insertion{};
    std::size_t total = 0, ram = 0, disk = 0;
    const auto start = Clock::now();
    for (const auto& seq : trace) {
        const auto begin = Clock::now();
        const auto hit = cache.match(seq);
        matching += Clock::now() - begin;
        ram += hit.ram_hit_tokens;
        disk += hit.disk_hit_tokens;
        total += seq.size();
        if (hit.disk_hit_tokens) cache.promote(seq);
        const auto before = Clock::now();
        const auto kept = cache.insert(seq, std::span(payload).first(seq.size() * width));
        insertion += Clock::now() - before;
        if (kept != seq.size()) throw std::logic_error("incomplete benchmark admission");
    }
    const auto elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    if (!cache.check_invariants()) throw std::logic_error("cache invariant failure");

    auto per_token = [total](Clock::duration time) {
        return std::chrono::duration<double, std::nano>(time).count() / static_cast<double>(total);
    };
    const auto percent = 100.0 / static_cast<double>(total);
    std::cout << std::fixed << std::setprecision(2)
              << "sessions=" << sessions << " requests=" << requests << " tokens=" << total
              << " match_ns/token=" << per_token(matching)
              << " insert_ns/token=" << per_token(insertion)
              << " RAM=" << ram * percent << "% disk=" << disk * percent
              << "% combined=" << (ram + disk) * percent
              << "% end_to_end_Mtoken/s=" << static_cast<double>(total) / elapsed / 1e6 << '\n';
}

} // namespace

int main(int argc, char** argv) try {
    if (argc > 2) throw std::invalid_argument("usage: radix_disk_bench [scratch-directory]");
    Scratch scratch(argc == 2 ? std::filesystem::path(argv[1]) : std::filesystem::temp_directory_path());
    run(scratch.dir / "local.slab", 12);
    run(scratch.dir / "wide.slab", 128);
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
