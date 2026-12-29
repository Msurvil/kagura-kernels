#pragma once

#include "collector.hpp"

#include <iosfwd>
#include <stdexcept>

namespace imatrix {

class FormatError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct DecodeLimits {
    std::uint32_t tensors = 100'000;
    std::uint64_t total_channels = 16'777'216;
    std::uint32_t name_bytes = 65'535;
};

[[nodiscard]] std::uint32_t crc32c(std::span<const std::byte> bytes) noexcept;

// One complete IMX1 stream, with no trailing data.
void write(std::ostream& output, const Collector& stats);
[[nodiscard]] Collector read(std::istream& input, DecodeLimits limits = {});
[[nodiscard]] std::vector<std::byte> encode(const Collector& stats);
[[nodiscard]] Collector decode(std::span<const std::byte> bytes, DecodeLimits limits = {});

} // namespace imatrix
