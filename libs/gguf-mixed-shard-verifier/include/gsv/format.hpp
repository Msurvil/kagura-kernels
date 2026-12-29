#pragma once

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace gsv {

enum class Code {
    io, magic, version, schema, limit, split, missing, duplicate,
    dtype, shape, overflow, alignment, sector, overlap, truncated, topology, integrity
};

class Error : public std::runtime_error {
public:
    Error(Code code, const std::string& message) : std::runtime_error(message), code_(code) {}
    [[nodiscard]] Code code() const noexcept { return code_; }
private:
    Code code_;
};

struct Layout {
    std::string_view name;
    std::uint32_t elements;
    std::uint32_t bytes;
};

[[nodiscard]] Layout layout(std::uint32_t type);
[[nodiscard]] std::uint64_t tensor_bytes(std::uint32_t type,
                                         std::span<const std::uint64_t> dimensions);

} // namespace gsv
