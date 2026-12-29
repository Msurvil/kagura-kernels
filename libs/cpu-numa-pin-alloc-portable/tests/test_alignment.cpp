#include "check.hpp"
#include <numa_alloc/portable_aligned_buffer.hpp>

#include <bit>
#include <cstdint>

int main() {
    using numa_alloc::PortableAlignedBuffer;
    const auto page = PortableAlignedBuffer::system_page_size();
    CHECK(page >= 64 && std::has_single_bit(page));
    constexpr std::size_t huge = PortableAlignedBuffer::large_page_size;
    const std::size_t alignments[] = {64, 128, 256, page, 2 * page, huge, 2 * huge};
    const std::size_t sizes[] = {1, 63, 64, page - 1, page, page + 1, huge + 3};
    for (const auto alignment : alignments) {
        for (const auto size : sizes) {
            PortableAlignedBuffer buffer(size, {.Alignment = alignment});
            const auto address = reinterpret_cast<std::uintptr_t>(buffer.data());
            CHECK(address != 0 && address % alignment == 0);
            CHECK(buffer.actual_alignment() >= alignment);
            CHECK(std::has_single_bit(buffer.actual_alignment()));
            CHECK(address / buffer.actual_alignment() % 2 == 1);
            CHECK(buffer.bytes().size() == size);
            CHECK(buffer.bytes().data() == buffer.data());
            buffer.bytes().front() = std::byte{1};
            buffer.bytes().back() = std::byte{2};
            CHECK(buffer.bytes().front() == (size == 1 ? std::byte{2} : std::byte{1}));
        }
    }
}
