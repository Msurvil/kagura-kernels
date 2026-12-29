#include "check.hpp"
#include "llc_scratch/pool.hpp"

#include <optional>
#include <type_traits>

int main() {
    using namespace llc_scratch;
    static_assert(!std::is_move_constructible_v<ScratchFrame>);
    PerCoreScratchPool pool(1, 1024);
    auto& arena = pool.worker(0);
    auto persistent = arena.alloc<int>(1);
    CHECK(persistent);
    *persistent.data = 7;
    float* saved = nullptr;
    {
        ScratchFrame outer(arena);
        auto values = arena.alloc<float>(5);
        CHECK(values);
        values.data[4] = 3.5f;
        const auto mark = arena.used();
        CHECK(test::throws<int>([&] {
            ScratchFrame inner(arena);
            auto tmp = arena.alloc<float>(32, 256);
            CHECK(tmp);
            saved = tmp.data;
            const auto used = arena.used();
            CHECK(arena.reset_round() == ScratchError::frame_active);
            CHECK(!arena.alloc<float>(512));
            CHECK(arena.used() == used);
            throw 1;
        }));
        CHECK(arena.used() == mark && values.data[4] == 3.5f);
        CHECK(arena.alloc<float>(32, 256).data == saved);
    }
    CHECK(arena.used() == sizeof(int) && *persistent.data == 7);
    CHECK(arena.reset_round() == ScratchError::none);

    std::optional<ScratchFrame> outer(std::in_place, arena);
    std::optional<ScratchFrame> inner(std::in_place, arena);
    outer.reset();
    CHECK(arena.check_integrity() == ScratchError::frame_order);
    inner.reset();
    CHECK(arena.reset_round() == ScratchError::frame_order);
    CHECK(arena.alloc<int>(1).error == ScratchError::frame_order);
}
