#include "check.hpp"
#include "../bench/workload.hpp"

int main() {
    constexpr std::size_t requests = 128;
    const auto totals = workload::replay(requests);
    CHECK(totals.valid);
    CHECK(totals.prefill_misses == requests * 1024);
    CHECK(totals.lru_prefill_misses == totals.prefill_misses);
    CHECK(totals.decode_accesses == requests * 128);
    CHECK(totals.shield_hits == requests * 120);
    CHECK(totals.lru_hits == requests * 56);
    CHECK(totals.shield_hits - totals.lru_hits == requests * 64);
}
