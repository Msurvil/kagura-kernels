#pragma once

#include <mxfp4/io.hpp>

#include <map>
#include <string>
#include <vector>

namespace mxfp4 {

struct HeaderLimits {
    std::uint64_t max_header_bytes = 100'000'000;
    std::size_t max_tensors = 1'000'000;
    std::size_t max_rank = 64;
};

struct Tensor {
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::uint64_t begin = 0;  // Half-open range relative to the data section.
    std::uint64_t end = 0;
};

struct Header {
    std::uint64_t data_start = 0;
    std::map<std::string, Tensor, std::less<>> tensors;
};

// Reads only the length and JSON. Validates all tensor ranges against size().
Header parse_header(Reader& source, HeaderLimits limits = {});

} // namespace mxfp4
