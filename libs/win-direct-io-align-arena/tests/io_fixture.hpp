#pragma once

#include "check.hpp"
#include "direct_io/direct_slice_planner.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace fixture {

inline std::vector<std::byte> contents() {
    std::mt19937 generator(0x39ca);
    std::vector<std::byte> data(256 * 1024);
    for (auto& byte : data) {
        byte = static_cast<std::byte>(generator() & 255u);
    }
    return data;
}

// The reader takes the planned offset and writes straight into the raw span.
template<class Reader>
void check_reads(std::span<const std::byte> file, std::size_t sector, Reader read) {
    direct_io::AlignedIoArena arena(65536, 1);
    const auto check_request = [&](std::size_t offset, std::size_t length) {
        auto view = direct_io::DirectSlicePlanner::try_acquire(arena, offset, length, sector);
        CHECK(view && view.raw_base() && view.raw_len() <= arena.block_size());
        CHECK(reinterpret_cast<std::uintptr_t>(view.raw_base()) % sector == 0);
        CHECK(view.aligned_offset() % sector == 0 && view.raw_len() % sector == 0);
        CHECK(view.aligned_offset() + view.head_pad() == offset);
        CHECK(view.head_pad() + length + view.tail_pad() == view.raw_len());
        CHECK(view.payload_ptr() == view.raw_base() + view.head_pad());
        std::fill(view.raw().begin(), view.raw().end(), std::byte{0x55});
        const auto received = read(view.aligned_offset(), view.raw());
        CHECK(view.payload_available(received));
        const auto expected = file.subspan(offset, length);
        CHECK(std::equal(view.payload().begin(), view.payload().end(), expected.begin(), expected.end()));
    };
    check_request(0, 1);
    check_request(sector - 1, 2);
    check_request(4097, 65535);
    check_request(65536, 65536);
    check_request(file.size() - 97, 97);
    std::mt19937 generator(17819);
    for (int i = 0; i < 512; ++i) {
        const std::size_t length = 1 + generator() % (arena.block_size() - sector);
        const std::size_t offset = generator() % (file.size() - length + 1);
        check_request(offset, length);
    }
    CHECK(arena.available() == 1);
}

} // namespace fixture
