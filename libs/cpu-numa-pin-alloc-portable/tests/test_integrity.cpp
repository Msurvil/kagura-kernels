#include "check.hpp"
#include <numa_alloc/portable_aligned_buffer.hpp>

#include <cstdint>
#include <vector>

int main() {
    using numa_alloc::PortableAlignedBuffer;
    constexpr std::size_t count = 3 * PortableAlignedBuffer::large_page_size + 131;
    std::vector<std::byte> reference(count);
    std::uint32_t seed = 0x41274a69u;
    for (auto& value : reference) {
        seed = seed * 1664525u + 1013904223u;
        value = static_cast<std::byte>(seed >> 24);
    }

    const numa_alloc::BufferPolicy policies[] = {
        {}, {.LockInRam = true}, {.PreferLargePages = true},
        {.PreferLargePages = true, .LockInRam = true, .PreferredNumaNode = 0, .Alignment = 65536}
    };
    for (const auto& policy : policies) {
        PortableAlignedBuffer buffer(count, policy);
        CHECK(buffer.size() == count);
        for (std::size_t i = 0; i < count; ++i) {
            CHECK(buffer.data()[i] == std::byte{0});
            buffer.data()[i] = reference[i];
        }
        buffer.prefault_pages();
        const auto& view = buffer;
        std::uint64_t expected = 0;
        std::uint64_t actual = 0;
        for (std::size_t i = 0; i < count; ++i) {
            CHECK(view.bytes()[i] == reference[i]);
            const auto weight = static_cast<std::uint64_t>(i + 1);
            expected += weight * std::to_integer<unsigned>(reference[i]);
            actual += weight * std::to_integer<unsigned>(view.data()[i]);
        }
        CHECK(actual == expected);
    }
}
