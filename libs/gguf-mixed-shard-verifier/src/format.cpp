#include "gsv/format.hpp"

#include <limits>

namespace gsv {

Layout layout(std::uint32_t type) {
    // Disk tags are sparse. Reserved and retired storage formats fail closed.
    switch (type) {
    case  0: return {"F32",      1,   4};
    case  1: return {"F16",      1,   2};
    case  2: return {"Q4_0",    32,  18};
    case  3: return {"Q4_1",    32,  20};
    case  6: return {"Q5_0",    32,  22};
    case  7: return {"Q5_1",    32,  24};
    case  8: return {"Q8_0",    32,  34};
    case  9: return {"Q8_1",    32,  36};
    case 10: return {"Q2_K",   256,  84};
    case 11: return {"Q3_K",   256, 110};
    case 12: return {"Q4_K",   256, 144};
    case 13: return {"Q5_K",   256, 176};
    case 14: return {"Q6_K",   256, 210};
    case 15: return {"Q8_K",   256, 292};
    case 16: return {"IQ2_XXS",256,  66};
    case 17: return {"IQ2_XS", 256,  74};
    case 18: return {"IQ3_XXS",256,  98};
    case 19: return {"IQ1_S",  256,  50};
    case 20: return {"IQ4_NL",  32,  18};
    case 21: return {"IQ3_S",  256, 110};
    case 22: return {"IQ2_S",  256,  82};
    case 23: return {"IQ4_XS", 256, 136};
    case 24: return {"I8",       1,   1};
    case 25: return {"I16",      1,   2};
    case 26: return {"I32",      1,   4};
    case 27: return {"I64",      1,   8};
    case 28: return {"F64",      1,   8};
    case 29: return {"IQ1_M",  256,  56};
    case 30: return {"BF16",     1,   2};
    case 34: return {"TQ1_0",  256,  54};
    case 35: return {"TQ2_0",  256,  66};
    case 39: return {"MXFP4",   32,  17};
    case 40: return {"NVFP4",   64,  36};
    case 41: return {"Q1_0",   128,  18};
    default: throw Error(Code::dtype, "unsupported tensor type " + std::to_string(type));
    }
}

std::uint64_t tensor_bytes(std::uint32_t type, std::span<const std::uint64_t> dimensions) {
    const auto block = layout(type);
    if (dimensions.empty() || dimensions.size() > 4 || dimensions[0] % block.elements != 0) {
        throw Error(Code::shape, "invalid tensor rank or incomplete row block");
    }
    std::uint64_t bytes = block.bytes;
    for (std::size_t i = 0; i < dimensions.size(); ++i) {
        const auto factor = i == 0 ? dimensions[i] / block.elements : dimensions[i];
        if (factor == 0) {
            throw Error(Code::shape, "empty tensor dimension");
        }
        if (bytes > std::numeric_limits<std::uint64_t>::max() / factor) {
            throw Error(Code::overflow, "tensor byte count overflow");
        }
        bytes *= factor;
    }
    return bytes;
}

} // namespace gsv
