// SPDX-License-Identifier: MIT
#pragma once

#include <wddm/staging_ring.hpp>

#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " #expr); } while (false)

namespace test {

using Bytes = std::vector<std::byte>;

template<class Exception, class Function>
void expect(Function function) {
    try {
        function();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("expected exception was not thrown");
}

constexpr std::size_t transfers = 50'000;
constexpr std::size_t group_size = 128;
constexpr std::size_t large = 512 * 1024;
constexpr std::size_t small = 8192;
constexpr std::size_t capacity = large + group_size * (small + 64);
constexpr std::byte guard{0xad};
constexpr wddm::Config stress_config{3, 64 * 1024 + 13, 2};

// Each of the 50,000 submits gets a distinct range until it has been
// verified. The same workload runs against the host and CUDA backends.
template<class ReadBack>
void parity(wddm::Ring& ring, ReadBack read_back) {
    Bytes expected(capacity, guard);
    Bytes actual(capacity);
    Bytes pool(4 * large);
    std::uint64_t state = 0xb9183aefdf573a69ULL;
    auto next = [&]() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    };
    std::size_t checked = 0;
    std::size_t submitted_bytes = 0;
    while (checked < transfers) {
        const auto count = (std::min)(group_size, transfers - checked);
        std::size_t offset = 9;
        for (std::size_t i = 0; i < count; ++i) {
            const auto id = checked + i;
            std::array<wddm::Chunk, 4> batch{};
            std::size_t remaining = i == 0 ? (id % 256 ? large : 64 * 1024)
                                            : 1 + next() % small;
            submitted_bytes += remaining;
            const auto parts = i == 0 ? 1 : 1 + next() % batch.size();
            for (std::size_t j = 0; j < parts; ++j) {
                const auto n = j + 1 == parts ? remaining : next() % (remaining + 1);
                auto* start = pool.data() + ((3 * j + id) % 4) * large;
                for (std::size_t k = 0; k < n; k += sizeof(state)) {
                    const auto bits = next();
                    std::memcpy(start + k, &bits, (std::min)(n - k, sizeof(bits)));
                }
                batch[j] = {{start, n}, offset};
                remaining -= n;
                offset += n + ((id % 3 == 0) ? 7 : 0);
            }
            offset += 11;
            CHECK(offset <= capacity);
            wddm::reference_copy(expected, batch);
            (void)ring.submit(batch);
            CHECK(ring.pending() <= ring.config().slots);
            // A backend keeping caller pointers instead of staging will fail.
            for (const auto& chunk : batch) {
                if (!chunk.source.empty()) {
                    pool[static_cast<std::size_t>(chunk.source.data() - pool.data())] ^= std::byte{0xff};
                }
            }
        }
        ring.drain();
        read_back(actual);
        if (expected != actual) {
            const auto diff = std::mismatch(expected.begin(), expected.end(), actual.begin());
            throw std::runtime_error("corruption in group starting at transfer " +
                std::to_string(checked) + " at byte " + std::to_string(diff.first - expected.begin()));
        }
        checked += count;
    }
    CHECK(ring.statistics().bytes == submitted_bytes);
    CHECK(ring.statistics().submissions > transfers);
    CHECK(ring.pending() == 0);
    std::cout << checked << " transfers, " << submitted_bytes << " bytes, 0 mismatches\n";
}

} // namespace test
