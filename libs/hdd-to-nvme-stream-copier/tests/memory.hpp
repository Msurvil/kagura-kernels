#pragma once

#include "support.hpp"
#include "pipeline.hpp"

#include <cstring>

namespace test {

// Each cursor belongs to a single stage. Storage is fixed before the workers start.
struct Memory : detail::Transfer {
    Bytes source, destination;
    std::size_t read_at = 0, written = 0, commits = 0;
    std::size_t read_limit = SIZE_MAX, write_limit = SIZE_MAX;
    Digest last{};

    explicit Memory(std::size_t length) : source(pattern(length)), destination(length) {}

    std::size_t read(std::span<std::byte> out) override {
        const auto count = std::min({out.size(), read_limit, source.size() - read_at});
        if (count) std::memcpy(out.data(), source.data() + read_at, count);
        read_at += count;
        return count;
    }
    std::size_t write(std::span<const std::byte> in) override {
        const auto count = std::min({in.size(), write_limit, destination.size() - written});
        if (count) std::memcpy(destination.data() + written, in.data(), count);
        written += count;
        return count;
    }
    bool checkpoint(std::uint64_t offset, const Digest& prefix) override {
        CHECK(offset == written);
        ++commits;
        last = prefix;
        return true;
    }
};

} // namespace test
