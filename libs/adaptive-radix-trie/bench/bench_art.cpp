// SPDX-License-Identifier: MIT
#include <adaptive_radix_trie/art_map.hpp>

#include <array>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>

namespace {
using Clock = std::chrono::steady_clock;
using Value = std::uint64_t;
using Pair = std::pair<const std::string, Value>;
using Tree = art::ArtMap<Value>;

// Shared by all allocator rebinds, including the hash table's bucket array.
std::size_t allocated = 0;
template<class T>
struct Meter {
    using value_type = T;
    Meter() = default;
    template<class U> Meter(const Meter<U>&) noexcept {}
    template<class U> bool operator==(const Meter<U>&) const noexcept { return true; }
    T* allocate(std::size_t n) {
        T* p = std::allocator<T>{}.allocate(n);
        allocated += n * sizeof(T);
        return p;
    }
    void deallocate(T* p, std::size_t n) noexcept {
        allocated -= n * sizeof(T);
        std::allocator<T>{}.deallocate(p, n);
    }
};
using Ordered = std::map<std::string, Value, std::less<std::string>, Meter<Pair>>;
using Hashed = std::unordered_map<std::string, Value, std::hash<std::string>,
                                  std::equal_to<std::string>, Meter<Pair>>;

template<class Map>
std::size_t memory(const Map& map) {
    if constexpr (std::is_same_v<Map, Tree>) {
        return map.memory_bytes();
    } else {
        std::size_t bytes = sizeof(Map) + allocated;
        for (const auto& item : map) {
            // Every generated key exceeds the inline capacity of std::string.
            bytes += item.first.capacity() + 1;
        }
        return bytes;
    }
}

constexpr unsigned group_size = 100;
constexpr unsigned scan_queries = 128;
constexpr unsigned trials = 3;

std::string digits(unsigned n, unsigned width) {
    auto s = std::to_string(n);
    s.insert(0, width - s.size(), '0');
    return s;
}

struct Workload {
    std::vector<std::string> keys, prefixes;
    std::vector<unsigned> inserts, lookups;
    Value expected_scan = 0;

    Workload(unsigned count, bool prompts) : inserts(count), lookups(count) {
        constexpr std::string_view tensors[] = {
            ".gate_proj.weight", ".up_proj.weight", ".down_proj.weight", ".output.bias"};
        constexpr std::string_view chunks[] = {
            "", " for a reader", " with experience", " in applied", " mathematics."};
        std::mt19937 rng(2026);
        const unsigned groups = count / group_size;
        keys.reserve(count);
        for (unsigned i = 0; i < count; ++i) {
            const unsigned item = i % group_size;
            if (!item) {
                const auto id = digits(i / group_size, 4);
                prefixes.push_back(prompts
                    ? "Answer from the supplied context.\nSummarize document " + id + ", section "
                    : "model.transformer.layers." + id + ".mlp.experts.");
            }
            std::string key = prefixes.back();
            if (prompts) {
                key += digits(item / 5, 2);
                for (unsigned j = 0; j <= item % 5; ++j) key.append(chunks[j]);
            } else {
                key += digits(item / 4, 2);
                key.append(tensors[item % 4]);
            }
            keys.push_back(std::move(key));
        }
        std::iota(inserts.begin(), inserts.end(), 0u);
        std::iota(lookups.begin(), lookups.end(), 0u);
        std::shuffle(inserts.begin(), inserts.end(), rng);
        std::shuffle(lookups.begin(), lookups.end(), rng);
        std::vector<unsigned> sample(groups);
        std::iota(sample.begin(), sample.end(), 0u);
        std::shuffle(sample.begin(), sample.end(), rng);
        std::vector<std::string> queries;
        for (unsigned i = 0; i < scan_queries; ++i) {
            const unsigned group = sample[i];
            queries.push_back(prefixes[group]);
            for (unsigned j = 1; j <= group_size; ++j) expected_scan += group * group_size + j;
        }
        prefixes = std::move(queries);
    }
};

template<class Map>
Value scan(const Map& map, const std::string& prefix) {
    Value sum = 0;
    if constexpr (std::is_same_v<Map, Tree>) {
        map.for_each_with_prefix(prefix, [&](std::string_view, Value v) { sum += v; });
    } else if constexpr (std::is_same_v<Map, Ordered>) {
        for (auto it = map.lower_bound(prefix);
             it != map.end() && it->first.starts_with(prefix); ++it) sum += it->second;
    } else {
        for (const auto& [k, v] : map) {
            if (k.starts_with(prefix)) sum += v;
        }
    }
    return sum;
}

double elapsed(Clock::time_point start, std::size_t count) {
    return std::chrono::duration<double, std::nano>(Clock::now() - start).count()
           / static_cast<double>(count);
}

struct Result { double insert, lookup, scan, bytes; };

template<class Map>
Result measure(const Workload& w) {
    if (allocated) throw std::runtime_error("unreleased storage between trials");
    const auto count = w.keys.size();
    Map map;
    auto start = Clock::now();
    if constexpr (std::is_same_v<Map, Hashed>) map.reserve(count);
    for (unsigned i : w.inserts) {
        if constexpr (std::is_same_v<Map, Tree>) map.insert(w.keys[i], Value{i + 1});
        else map.emplace(w.keys[i], Value{i + 1});
    }
    const double insert_ns = elapsed(start, count);
    if (map.size() != count) throw std::runtime_error("incorrect insertion count");

    Value hits = 0;
    start = Clock::now();
    for (unsigned i : w.lookups) {
        if constexpr (std::is_same_v<Map, Tree>) {
            if (auto* v = map.find(w.keys[i])) hits += *v;
        } else {
            if (auto it = map.find(w.keys[i]); it != map.end()) hits += it->second;
        }
    }
    const double lookup_ns = elapsed(start, count);
    if (hits != static_cast<Value>(count) * (count + 1) / 2)
        throw std::runtime_error("incorrect lookup checksum");

    Value sum = 0;
    start = Clock::now();
    for (const auto& prefix : w.prefixes) sum += scan(map, prefix);
    const double scan_ns = elapsed(start, w.prefixes.size());
    if (sum != w.expected_scan) throw std::runtime_error("incorrect prefix checksum");
    if constexpr (std::is_same_v<Map, Tree>) {
        if (!map.verify_invariants()) throw std::runtime_error("invalid tree");
    }
    return {insert_ns, lookup_ns, scan_ns, static_cast<double>(memory(map)) / static_cast<double>(count)};
}

template<class Map>
void report(std::string_view name, const Workload& w) {
    std::array<Result, trials> rows{};
    for (auto& row : rows) row = measure<Map>(w);
    if (allocated) throw std::runtime_error("unreleased storage after trial");
    std::cout << std::left << std::setw(21) << name << std::right;
    for (auto column : {&Result::insert, &Result::lookup, &Result::scan, &Result::bytes}) {
        std::sort(rows.begin(), rows.end(), [column](const Result& a, const Result& b) {
            return a.*column < b.*column;
        });
        std::cout << std::setw(15) << rows[trials / 2].*column;
    }
    std::cout << '\n';
}
} // namespace

int main(int argc, char** argv) {
    unsigned count = 100000;
    if (argc > 1) {
        const std::string_view arg(argv[1]);
        auto [end, ec] = std::from_chars(arg.data(), arg.data() + arg.size(), count);
        if (argc != 2 || ec != std::errc{} || end != arg.data() + arg.size()
            || count < 100000 || count > 500000) {
            std::cerr << "Usage: bench_art [100000..500000]\n";
            return 2;
        }
    }
    std::cout << std::fixed << std::setprecision(1) << count << " keys, median of " << trials
              << " runs, " << scan_queries << " scans of " << group_size << " keys each\n";
    for (bool prompts : {false, true}) {
        const Workload workload(count, prompts);
        std::cout << '\n' << std::left << std::setw(21) << (prompts ? "prompt prefixes" : "tensor names")
                  << std::right << std::setw(15) << "insert ns/op" << std::setw(15) << "lookup ns/op"
                  << std::setw(15) << "scan ns/op" << std::setw(15) << "bytes/key" << '\n';
        report<Tree>("ArtMap", workload);
        report<Hashed>("std::unordered_map", workload);
        report<Ordered>("std::map", workload);
    }
}
