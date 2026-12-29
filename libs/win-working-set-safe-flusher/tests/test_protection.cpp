#include "mock.hpp"

#include <limits>

using namespace wsf;

int main() {
    test::Pages pages(8);
    const auto page = pages.page;
    RegionRegistry registry(6);
    const auto hot = registry.add(pages[1], 2 * page, RegionClass::HotComputePool, 0).value();
    const auto tier = registry.add(pages[4], 2 * page, RegionClass::Tier2ExpertPool, 0).value();
    test::Mock mock;
    TargetedFlusher flusher(registry, test::config, mock.backend());

    for (auto id : {hot, tier}) {
        CHECK(!registry.remove(id));
        auto snapshot = registry.get(id).value();
        CHECK(!is_reclaimable(snapshot.kind));
        for (auto kind : {RegionClass::ScratchArena, RegionClass::ColdMappedFile}) {
            snapshot.kind = kind;
            CHECK(registry.get(id)->kind != kind);
            auto* base = static_cast<std::byte*>(snapshot.base);
            CHECK(!registry.add(base, page, kind, 0));
            CHECK(!registry.add(base - page, 2 * page, kind, 0));
            CHECK(!registry.add(base + page, 2 * page, kind, 0));
            CHECK(!registry.add(base - page, 4 * page, kind, 0));
        }
        CHECK(flusher.prefetch(id, 0).status == Status::Rejected);
    }
    for (std::uint64_t epoch = 0; epoch < 1000; ++epoch) {
        const auto report = flusher.poll((epoch % 3) * 150, epoch);
        CHECK(report.attempted == 0 && report.failed == 0);
    }
    CHECK(mock.calls == 0);

    // Valid neighbors on both sides of the protected intervals.
    const auto file = registry.add(pages[0], page, RegionClass::ColdMappedFile, 1000).value();
    CHECK(registry.add(pages[3], page, RegionClass::ScratchArena, 1000));
    CHECK(registry.add(pages[6], 2 * page, RegionClass::ColdMappedFile, 1000));
    CHECK(flusher.poll(0, std::numeric_limits<std::uint64_t>::max()).attempted == 3);
    CHECK(mock.calls == 3);
    CHECK(mock.log[0].region.base == pages[0] && mock.log[0].region.bytes == page);
    CHECK(mock.log[1].region.base == pages[3] && mock.log[1].region.bytes == page);
    CHECK(mock.log[2].region.base == pages[6] && mock.log[2].region.bytes == 2 * page);
    CHECK(registry.get(hot)->last_access == 0 && registry.get(tier)->last_access == 0);
    CHECK(registry.remove(file));
    CHECK(flusher.prefetch(file, 0).status == Status::Rejected);
    CHECK(mock.calls == 3);
}
