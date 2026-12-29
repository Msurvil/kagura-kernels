#include "check.hpp"
#include <numa_alloc/portable_aligned_buffer.hpp>

#include <limits>
#include <stdexcept>
#include <vector>

#ifndef _WIN32
#include <sys/mman.h>
#endif

int main() {
    using numa_alloc::PortableAlignedBuffer;
    const auto page = PortableAlignedBuffer::system_page_size();
    constexpr std::size_t pages = 257;
    PortableAlignedBuffer buffer((pages - 1) * page + 1);
    buffer.prefault_pages();
#ifndef _WIN32
    std::vector<unsigned char> resident(pages);
    CHECK(::mincore(buffer.data(), buffer.size(), resident.data()) == 0);
    for (const auto entry : resident) {
        CHECK((entry & 1) != 0);
    }
#endif
    for (std::size_t i = 0; i < buffer.size(); ++i) {
        buffer.data()[i] = static_cast<std::byte>(i % 251);
    }
    const std::size_t strides[] = {1, 3, page - 5, page, page * 3,
                                   buffer.size(), std::numeric_limits<std::size_t>::max()};
    for (const auto stride : strides) {
        buffer.prefault_pages(stride);
    }
    test::expect_throw<std::invalid_argument>([&] { buffer.prefault_pages(0); });
    for (std::size_t i = 0; i < buffer.size(); ++i) {
        CHECK(buffer.data()[i] == static_cast<std::byte>(i % 251));
    }
}
