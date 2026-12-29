#include "check.hpp"
#include "wddm/budget.hpp"

#include <array>
#include <limits>

int main() {
    using namespace wddm;
    constexpr std::array frames{
        ReplayFrame{4096 * MiB, 2048 * MiB, 200 * MiB},
        ReplayFrame{4096 * MiB, 2048 * MiB, 1200 * MiB},
        ReplayFrame{3072 * MiB, 2048 * MiB, 1024 * MiB}
    };
    ReplayBudgetSource replay(frames);
    VramBudgetSource& source = replay;
    VramBudget sample{};
    replay.set_workload_bytes(1024 * MiB);
    CHECK(source.query(sample));
    CHECK(sample.free_dedicated_vram() == 824 * MiB);
    CHECK(sample.shared_spill_bytes == 0);
    CHECK(source.query(sample));
    CHECK(sample.dedicated_usage_bytes == sample.dedicated_budget_bytes);
    CHECK(sample.free_dedicated_vram() == 0);
    CHECK(sample.shared_spill_bytes == 176 * MiB);
    replay.set_workload_bytes(0);
    CHECK(source.query(sample));
    CHECK(sample.free_dedicated_vram() == 0 && sample.shared_spill_bytes == 0);
    CHECK(!source.query(sample));
    CHECK(sample.dedicated_usage_bytes == 3072 * MiB);
    replay.rewind();
    CHECK(source.query(sample));
    CHECK(sample.free_dedicated_vram() == 1848 * MiB);
    ReplayBudgetSource empty({});
    CHECK(!empty.query(sample));

    constexpr auto limit = (std::numeric_limits<std::uint64_t>::max)();
    constexpr std::array extremes{ReplayFrame{limit, limit - 1, 3},
                                  ReplayFrame{0, limit, 1}};
    ReplayBudgetSource large(extremes);
    large.set_workload_bytes(1);
    CHECK(large.query(sample));
    CHECK(sample.dedicated_usage_bytes == limit && sample.shared_spill_bytes == 3);
    CHECK(large.query(sample));
    CHECK(sample.dedicated_usage_bytes == 0 && sample.shared_spill_bytes == limit);
    CHECK(VramBudget{10, 17, 3}.effective_spill_bytes() == 7);
    CHECK(VramBudget{10, 17, 9}.effective_spill_bytes() == 9);

#ifdef _WIN32
    VramBudget live{48 * MiB, 42 * MiB, 0};
    Win32BudgetSource callback(&live, [](void* context, VramBudget& result) noexcept {
        result = *static_cast<VramBudget*>(context);
        return result.dedicated_budget_bytes != 0;
    });
    CHECK(callback.query(sample));
    CHECK(sample.free_dedicated_vram() == 6 * MiB);
    live = {};
    CHECK(!callback.query(sample));
    CHECK(sample.dedicated_usage_bytes == 42 * MiB);
    Win32BudgetSource missing(nullptr, nullptr);
    CHECK(!missing.query(sample));
#endif
}
