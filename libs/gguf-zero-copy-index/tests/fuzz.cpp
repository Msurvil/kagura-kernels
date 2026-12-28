// SPDX-License-Identifier: MIT
#include "fixture.hpp"
#include "verify.hpp"

#include <random>

using namespace gguf;

namespace {

void inspect(const Value& value) {
    if (auto array = value.array()) {
        while (array->remaining()) {
            const auto next = array->next();
            CHECK(next);
            inspect(*next);
        }
    } else if (value.type() == ValueType::string) {
        CHECK(value.as<std::string_view>()->size() + 8 == value.bytes().size());
    } else CHECK(!value.bytes().empty());
}

void fuzz_parser(std::mt19937& rng) {
    const std::array seeds{fixture::sample(), fixture::sample(std::endian::big)};
    fixture::Bytes bytes;
    for (unsigned i = 0; i < 20000; ++i) {
        const auto& seed = seeds[i % 2];
        bytes = seed.bytes;
        const auto edits = 1 + rng() % 6;
        for (unsigned j = 0; j < edits; ++j) {
            const auto at = rng() % seed.directory_size;
            switch (rng() % 4) {
            case 0: bytes[at] ^= static_cast<std::byte>(1u << (rng() % 8)); break;
            case 1: bytes[at] = static_cast<std::byte>(rng() & 255u); break;
            case 2: std::fill_n(bytes.data() + at, 8, std::byte{255}); break;
            case 3: std::fill_n(bytes.data() + at, 4, std::byte{0}); break;
            }
        }
        if (rng() % 4 == 0) bytes.resize(rng() % bytes.size());
        const auto parsed = parse(bytes);
        if (!parsed) {
            CHECK(parsed.error.offset <= bytes.size() && !parsed.error.message.empty());
            continue;
        }
        for (const auto& kv : parsed.value.metadata()) {
            CHECK(parsed.value.find_metadata(kv.key) == &kv.value);
            inspect(kv.value);
        }
        for (const auto& t : parsed.value.tensors()) {
            CHECK(parsed.value.find_tensor(t.name) == &t);
            CHECK(t.file_offset % parsed.value.alignment() == 0);
            CHECK(t.file_offset <= bytes.size() && t.byte_size <= bytes.size() - t.file_offset);
        }
    }
}

void fuzz_planner(std::mt19937& rng) {
    for (unsigned i = 0; i < 5000; ++i) {
        const std::uint64_t sector = 1ULL << (rng() % 15);
        const PlanOptions options{sector, rng() % (sector * 4), sector * (1 + rng() % 12),
                                  1u + static_cast<std::size_t>(rng() % 8)};
        std::vector<Slice> requests(rng() % 32);
        std::array<bool, 160> needed{};
        for (auto& r : requests) {
            r = {rng() % (128 * sector), rng() % (20 * sector)};
            if (r.length)
                for (auto s = r.offset / sector; s <= (r.offset + r.length - 1) / sector; ++s)
                    needed[s] = true;
        }
        const auto result = plan(requests, options);
        CHECK(result);
        verify(requests, options, result.value);
        // Independent sector bitmap detects spurious reads and excessive gaps.
        std::size_t gaps = 0;
        for (auto read : result.value.segments()) {
            const auto begin = read.offset / sector;
            const auto end = (read.offset + read.length) / sector;
            CHECK(end <= needed.size() && needed[begin] && needed[end - 1]);
            std::uint64_t skipped = 0;
            for (auto s = begin; s < end; ++s) {
                if (!needed[s]) skipped += sector;
                else if (skipped) {
                    CHECK(skipped <= options.max_gap_bytes);
                    ++gaps;
                    skipped = 0;
                }
            }
        }
        CHECK(gaps == result.value.metrics().coalesced_gaps);
    }
}

} // namespace

int main() {
    std::mt19937 rng(0x61a2f17u);
    fuzz_parser(rng);
    fuzz_planner(rng);
    std::puts("20000 GGUF mutations and 5000 planner workloads passed");
}
