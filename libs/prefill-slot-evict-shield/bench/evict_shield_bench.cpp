#include "workload.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace bench {

constexpr std::size_t operations = 1U << 20;
constexpr std::size_t samples = 7;
constexpr std::size_t requests = 512;

enum class Operation { Lookup, PrefillEvict, DecodeEvict };

template<Operation operation>
bool measure(std::string_view name) {
    using Clock = std::chrono::steady_clock;
    std::array<double, samples> durations{};
    std::uint64_t checksum = 0;
    for (std::size_t sample = 0; sample < samples; ++sample) {
        evict_shield::SlotManager manager(workload::config);
        for (std::size_t i = 0; i < workload::config.capacity; ++i) {
            if (manager.DecodeStep(i).status != evict_shield::Status::Inserted) {
                return false;
            }
        }
        if constexpr (operation == Operation::PrefillEvict) {
            if (!manager.EnterPrefill(sample, operations)) {
                return false;
            }
        }

        const auto start = Clock::now();
        for (std::size_t i = 0; i < operations; ++i) {
            if constexpr (operation == Operation::Lookup) {
                const auto slot = manager.Lookup((i * 53 + sample) % workload::config.capacity);
                if (slot == evict_shield::no_slot) {
                    return false;
                }
                checksum += slot;
            } else {
                const auto key = workload::config.capacity + i;
                const auto result = operation == Operation::PrefillEvict
                    ? manager.PrefillStep(key, i) : manager.DecodeStep(key);
                if (!result.evicted) {
                    return false;
                }
                checksum += *result.evicted;
            }
        }
        const auto stop = Clock::now();
        durations[sample] = std::chrono::duration<double>(stop - start).count();
        if (!manager.CheckInvariants() || durations[sample] <= 0.0) {
            return false;
        }
    }
    std::sort(durations.begin(), durations.end());
    const double seconds = durations[samples / 2];
    std::cout << std::left << std::setw(21) << name << std::right << std::fixed
              << std::setprecision(0) << std::setw(11) << operations / seconds << " ops/s  "
              << std::setprecision(2) << std::setw(6) << seconds * 1e9 / operations
              << " ns/op  checksum " << checksum << '\n';
    return true;
}

bool compare() {
    const auto totals = workload::replay(requests);
    if (!totals.valid || totals.prefill_misses != totals.lru_prefill_misses) {
        return false;
    }
    const auto rate = [routes = totals.decode_accesses](std::size_t hits) {
        return 100.0 * static_cast<double>(hits) / static_cast<double>(routes);
    };
    const auto saved = static_cast<std::int64_t>(totals.shield_hits) -
                       static_cast<std::int64_t>(totals.lru_hits);
    std::cout << requests << " requests, " << workload::prompt << " Prefill + "
              << workload::decode << " Decode tokens, " << totals.decode_accesses
              << " Decode accesses\n"
              << "Prefill cold fetches per policy  " << totals.prefill_misses << '\n'
              << "Post-prefill Decode hit rate\n"
              << "  Shield     " << rate(totals.shield_hits) << "%  ("
              << totals.decode_accesses - totals.shield_hits << " cold fetches)\n"
              << "  Plain LRU  " << rate(totals.lru_hits) << "%  ("
              << totals.decode_accesses - totals.lru_hits << " cold fetches)\n"
              << "Saved cold fetches  " << saved << '\n';
    return true;
}

}  // namespace bench

int main() {
    std::cout << "Shield, " << workload::config.capacity << " slots, floor "
              << workload::config.min_decode_floor << ", tail " << workload::config.tail_tokens
              << " tokens\nMedian of " << bench::samples << " runs of " << bench::operations
              << " operations\n";
    if (!bench::measure<bench::Operation::Lookup>("Resident lookup") ||
        !bench::measure<bench::Operation::PrefillEvict>("Prefill miss + evict") ||
        !bench::measure<bench::Operation::DecodeEvict>("Decode miss + evict") ||
        !bench::compare()) {
        std::cerr << "Benchmark validation failed\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
