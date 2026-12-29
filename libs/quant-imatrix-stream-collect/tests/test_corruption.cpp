#include "test.hpp"

#include <sstream>

namespace {
using Bytes = std::vector<std::byte>;

void put(Bytes& b, std::size_t offset, std::uint64_t value, unsigned n) {
    for (unsigned j = 0; j < n; ++j) b.at(offset + j) = static_cast<std::byte>(value >> (8 * j));
}

void repair(Bytes& b, std::size_t begin, std::size_t end) {
    ::put(b, end, imatrix::crc32c(std::span(b).subspan(begin, end - begin)), 4);
}

void reject(const Bytes& b) {
    EXPECT_THROW(imatrix::FormatError, imatrix::decode(b));
}
}

int main() {
    imatrix::Collector source;
    constexpr float x[] = {2, 3};
    source.add_tensor("a", 1, {imatrix::Summation::fp64, true, true}).add(x);
    source.add_tensor("b", 2).add(x);
    const auto original = imatrix::encode(source);
    for (std::size_t i = 0; i < original.size(); ++i) {
        EXPECT_THROW(imatrix::FormatError, imatrix::decode(std::span(original).first(i)));
        for (unsigned j = 0; j < 8; ++j) {
            auto b = original;
            b[i] ^= static_cast<std::byte>(1u << j);
            ::reject(b);
        }
    }
    auto trailing = original;
    trailing.push_back(std::byte{0});
    ::reject(trailing);
    for (imatrix::DecodeLimits limits : {imatrix::DecodeLimits{1, 3, 1}, {2, 2, 1}, {2, 3, 0}})
        EXPECT_THROW(imatrix::FormatError, imatrix::decode(original, limits));
    CHECK(imatrix::decode(original, {2, 3, 1}).tensors().size() == 2);

    // Malformed records with valid checksums exercise the structural checks.
    constexpr std::size_t payload = 37, second = payload + 32 + 4;
    auto mutate = [&](std::size_t offset, std::uint64_t value, unsigned n,
                      std::size_t begin, std::size_t end) {
        auto b = original;
        ::put(b, offset, value, n);
        ::repair(b, begin, end);
        ::reject(b);
    };
    mutate(4, 2, 2, 0, 12);
    mutate(6, 1, 2, 0, 12);
    mutate(8, 0xffffffff, 4, 0, 12);
    mutate(18, 8, 2, 16, 33);
    mutate(20, 0, 4, 16, 33);
    mutate(20, 0xffffffff, 4, 16, 33);
    mutate(24, imatrix::Tensor::max_tokens + 1, 8, 16, 33);
    mutate(24, 0, 8, 16, 33);
    mutate(32, 0, 1, 16, 33);
    mutate(second + 16, 'a', 1, second, second + 17);
    for (std::size_t i = 0; i < 4; ++i)
        mutate(payload + 8 * i, 0x7ff8000000000001ull, 8, payload, second - 4);
    for (int index : {0, 2, 3})
        mutate(payload + 8 * index, std::bit_cast<std::uint64_t>(-1.0), 8, payload, second - 4);
    mutate(second + 21, 80, 1, second + 21, original.size() - 4);
    mutate(second + 22, 0, 1, second + 21, original.size() - 4);
    mutate(second + 23, 0, 1, second + 21, original.size() - 4);

    std::stringstream stream;
    imatrix::write(stream, source);
    stream.put('!');
    EXPECT_THROW(imatrix::FormatError, imatrix::read(stream));
    std::istringstream truncated("IMX1");
    EXPECT_THROW(imatrix::FormatError, imatrix::read(truncated));
    std::ostringstream failed;
    failed.setstate(std::ios::badbit);
    EXPECT_THROW(std::ios_base::failure, imatrix::write(failed, source));
}
