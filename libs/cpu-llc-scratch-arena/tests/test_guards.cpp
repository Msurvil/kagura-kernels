#include "check.hpp"
#include "llc_scratch/pool.hpp"

#include <algorithm>

namespace llc_scratch {

// Inject faults in the reserved storage, without indexing beyond a user array.
struct ArenaTestAccess {
    static void flip(ScratchArena& arena, bool prefix) {
        auto* guard = prefix ? arena.base_ - ScratchArena::guard_bytes
                             : arena.base_ + arena.capacity_;
        guard[prefix ? 0 : ScratchArena::guard_bytes - 1] ^= std::byte{1};
    }
};

} // namespace llc_scratch

int main() {
    using namespace llc_scratch;
    for (std::size_t capacity : {1u, 63u, 64u, 3952u, 3953u, 4096u, 8193u}) {
        PerCoreScratchPool pool(3, capacity);
        for (std::size_t w = 0; w < pool.size(); ++w) {
            auto& arena = pool.worker(w);
            auto bytes = arena.alloc<std::byte>(capacity);
            CHECK(bytes);
            std::fill_n(bytes.data, capacity, std::byte{0xff});
            CHECK(!arena.alloc<std::byte>(1));
            CHECK(arena.reset_round() == ScratchError::none);
        }
        auto& first = pool.worker(0);
        ArenaTestAccess::flip(first, true);
        CHECK(first.reset_round() == ScratchError::guard_corrupt);
        auto& second = pool.worker(1);
        {
            ScratchFrame frame(second);
            ArenaTestAccess::flip(second, false);
        }
        ArenaTestAccess::flip(second, false);
        CHECK(second.alloc<int>(1).error == ScratchError::guard_corrupt);
        CHECK(second.check_integrity() == ScratchError::guard_corrupt);
        CHECK(pool.worker(2).check_integrity() == ScratchError::none);
    }
}
