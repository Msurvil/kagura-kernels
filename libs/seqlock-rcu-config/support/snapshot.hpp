// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstdint>

struct Snapshot {
    std::uint64_t version;
    std::array<std::uint64_t, 14> fields;
    std::uint64_t checksum;

    static Snapshot make(std::uint64_t version) noexcept {
        Snapshot result{version, {}, 0};
        auto state = version;
        for (auto& field : result.fields) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            field = state;
        }
        result.checksum = result.compute_checksum();
        return result;
    }

    [[nodiscard]] std::uint64_t compute_checksum() const noexcept {
        auto hash = version;
        for (const auto field : fields) {
            hash = (hash ^ field) * 1099511628211ULL;
        }
        return hash;
    }

    bool operator==(const Snapshot&) const = default;
};

static_assert(sizeof(Snapshot) == 128);
