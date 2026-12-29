#include "mock.hpp"

#include <limits>
#include <type_traits>

using namespace wsf;

int main() {
    static_assert(!std::is_move_constructible_v<RegionRegistry>);
    static_assert(!std::is_copy_assignable_v<RegionRegistry>);
    test::Pages pages(8);
    const auto page = pages.page;
    constexpr auto file = RegionClass::ColdMappedFile;
    constexpr auto scratch = RegionClass::ScratchArena;
    constexpr auto unknown = static_cast<RegionClass>(255);
    RegionRegistry empty(0);
    CHECK(!empty.add(pages[0], page, file, 0));
    RegionRegistry registry(3);
    CHECK(registry.capacity() == 3);
    CHECK(!registry.add(nullptr, page, file, 1));
    CHECK(!registry.add(pages[0], 0, file, 1));
    CHECK(!registry.add(pages[0] + 1, page, file, 1));
    CHECK(!registry.add(pages[0], page - 1, file, 1));
    CHECK(!registry.add(pages[0], page + 1, file, 1));
    CHECK(!registry.add(pages[0], page, unknown, 1));
    CHECK(registry.bytes(unknown) == 0);
    const auto top = std::numeric_limits<std::uintptr_t>::max();
    CHECK(!registry.add(reinterpret_cast<void*>(top - top % page), page, file, 1));
    CHECK(registry.size() == 0 && registry.bytes() == 0);

    const auto first = registry.add(pages[2], 3 * page, file, 1).value();
    CHECK(!registry.add(pages[1], 2 * page, scratch, 2));
    CHECK(!registry.add(pages[4], 2 * page, scratch, 2));
    CHECK(!registry.add(pages[3], page, scratch, 2));
    CHECK(!registry.add(pages[2], 3 * page, file, 2));
    CHECK(!registry.add(pages[0], 6 * page, file, 2));
    CHECK(registry.add(pages[1], page, file, 1));
    CHECK(registry.add(pages[5], page, scratch, 1));
    CHECK(registry.size() == 3 && registry.bytes() == 5 * page);
    CHECK(registry.bytes(file) == 4 * page && registry.bytes(scratch) == page);
    CHECK(!registry.add(pages[6], page, scratch, 2));

    RegionRegistry other(1);
    CHECK(other.add(pages[0], page, scratch, 0));
    CHECK(!other.touch(first, 2) && !other.get(first) && !other.remove(first));
    CHECK(!registry.get({}) && !registry.touch({}, 2) && !registry.remove({}));
    CHECK(registry.touch(first, 5));
    CHECK(!registry.touch(first, 4));
    CHECK(registry.get(first)->last_access == 5);
    CHECK(registry.remove(first) && !registry.remove(first));
    CHECK(registry.size() == 2 && registry.bytes(file) == page);
    CHECK(!registry.add(pages[2], page, scratch, 4));
    const auto next = registry.add(pages[2], page, scratch, 5).value();
    CHECK(next != first && !registry.get(first) && !registry.touch(first, 5));
    CHECK(!registry.remove(first) && registry.get(next)->base == pages[2]);
    CHECK(registry.bytes() == 3 * page && registry.bytes(scratch) == 2 * page);
}
