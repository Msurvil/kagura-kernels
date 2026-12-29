#pragma once

#include "ggdiff/archive.hpp"

#include <limits>
#include <stdexcept>
#include <string_view>

namespace ggdiff::detail {

using u64 = std::uint64_t;
constexpr u64 max_tensors = 1'000'000;
constexpr u64 max_name = 1'048'576;

[[noreturn]] inline void invalid(const char* message) {
    throw std::runtime_error(message);
}

inline u64 product(u64 x, u64 y) {
    if (y && x > std::numeric_limits<u64>::max() / y) invalid("integer overflow");
    return x * y;
}

enum class Code {
    F32, F16, BF16, F64, I8, I16, I32, I64, U8, U16, U32, U64, Bool,
    E4M3, E5M2, E8M0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1,
    Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, MXFP4, MXFP8
};

struct Layout {
    Code code;
    std::string_view name;
    unsigned block;
    unsigned bytes;
    std::uint32_t gguf_id;
};

const Layout& layout(std::string_view name);
const Layout& gguf_layout(std::uint32_t id);
float decode(Code code, const std::uint8_t* block, unsigned index) noexcept;
void measure(Tensor& t);
void validate_utf8(std::string_view s);

class Header {
public:
    Header(std::ifstream& stream, u64 size) : file(stream), limit(size) {}
    void read(char* dest, u64 n);
    void skip(u64 n);
    std::uint32_t uint32();
    u64 uint64();
    u64 remaining() const { return limit - pos; }
    std::ifstream& file;
    u64 pos = 0;
    u64 limit;
};

u64 parse_gguf(Header& h, std::vector<Tensor>& tensors);
u64 parse_safetensors(Header& h, std::vector<Tensor>& tensors);

} // namespace ggdiff::detail
