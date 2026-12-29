#include "check.hpp"
#include "llc_scratch/pool.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

int main() {
    using namespace llc_scratch;
    const std::array<CoreLocation, 7> map{{
        {3, 2}, {1, 5}, {1, 1}, {3, 0}, {1, 5}, {2, 1}, {1, 0}
    }};
    const std::array<std::size_t, 7> expected{6, 2, 1, 4, 5, 3, 0};
    PerCoreScratchPool pool(map, 2029);
    CHECK(pool.size() == map.size());
    std::uintptr_t previous = 0;
    for (auto id : expected) {
        auto& arena = pool.worker(id);
        CHECK(arena.location() == map[id]);
        const auto allocation = arena.alloc<std::byte>(1);
        CHECK(allocation);
        const auto address = reinterpret_cast<std::uintptr_t>(allocation.data);
        if (previous) {
            CHECK(address - previous == pool.stride_bytes());
        }
        previous = address;
    }

    const auto detected = llc_scratch::detect_cores();
    CHECK(!detected.empty());
    CHECK(std::is_sorted(detected.begin(), detected.end()));
    CHECK(std::adjacent_find(detected.begin(), detected.end()) == detected.end());
    PerCoreScratchPool automatic(detected.size() + 1, 64);
    for (std::size_t w = 0; w < automatic.size(); ++w) {
        CHECK(automatic.worker(w).location() == detected[w % detected.size()]);
    }
}
