#include "../support/mapping.hpp"
#include "check.hpp"
#include "wsf/flusher.hpp"

#include <algorithm>
#include <cerrno>

using namespace wsf;
using support::Mapping;

namespace {
bool filled(const std::byte* base, std::size_t bytes, std::byte value) {
    return std::all_of(base, base + bytes, [value](auto actual) { return actual == value; });
}
} // namespace

int main() {
    const auto page = page_size();
    CHECK(page > 0);
    CHECK(host_free_bytes().has_value());
    Mapping arena(Mapping::Kind::Scratch, 3 * page);
    Mapping file(Mapping::Kind::File, 3 * page);
    const std::byte sentinel{0xac};
    std::fill_n(arena.data(), 3 * page, sentinel);
    std::fill_n(file.data(), 3 * page, std::byte{0x75});

    RegionRegistry registry(4);
    CHECK(registry.add(arena.data(), page, RegionClass::HotComputePool, 0));
    CHECK(registry.add(arena.data() + page, page, RegionClass::ScratchArena, 0));
    CHECK(registry.add(arena.data() + 2 * page, page, RegionClass::Tier2ExpertPool, 0));
    const auto view = registry.add(file.data() + page, page, RegionClass::ColdMappedFile, 0).value();
    TargetedFlusher flusher(registry, {10, 20, 30, 2, 1});
    const auto low = flusher.poll(15, 2);
    CHECK(low.attempted == 1 && low.scratch_bytes_discarded == 0);
#ifdef _WIN32
    CHECK(low.failed == 0 && low.file_bytes_processed == page);
#else
    // Older kernels may reject the cooling hint even after a successful sync.
    CHECK(low.failed == 0 || low.last_error.status == Status::Unsupported ||
          low.last_error.system_error == EINVAL);
#endif
    CHECK(filled(arena.data(), 3 * page, sentinel));
    const auto critical = flusher.poll(0, 3);
    CHECK(critical.attempted == 2 && critical.file_bytes_processed == page);
#ifdef _WIN32
    CHECK((critical.failed == 0 && critical.scratch_bytes_discarded == page) ||
          (critical.failed == 1 && critical.last_error.status == Status::Unsupported));
#else
    CHECK(critical.failed == 0 && critical.scratch_bytes_discarded == page);
#ifdef __linux__
    CHECK(filled(arena.data() + page, page, std::byte{0}));
#endif
#endif
    CHECK(filled(arena.data(), page, sentinel));
    CHECK(filled(arena.data() + 2 * page, page, sentinel));
    const auto hint = flusher.prefetch(view, 4);
    CHECK(hint.ok() || hint.status == Status::Unsupported);
    CHECK(filled(file.data(), 3 * page, std::byte{0x75}));
}
