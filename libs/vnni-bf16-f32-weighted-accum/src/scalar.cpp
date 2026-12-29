#include "kernels.hpp"

namespace vnni::detail {
namespace {

template<auto convert_one, class In, class Out>
void convert(const In* src, Out* dst, std::size_t count) noexcept {
#if defined(_MSC_VER)
#pragma loop(no_vector)
#endif
    for (std::size_t i = 0; i < count; ++i) {
        dst[i] = convert_one(src[i]);
    }
}

constexpr float identity(float x) noexcept { return x; }

template<auto decode, class T>
void accumulate(Shape shape, const T* experts, const float* weights, float* out) noexcept {
    for (std::size_t m = 0; m < shape.rows; ++m) {
#if defined(_MSC_VER)
#pragma loop(no_vector)
#endif
        for (std::size_t h = 0; h < hidden_size; ++h) {
            float sum = 0.0f;
#if defined(_MSC_VER)
#pragma loop(no_vector)
#endif
            for (std::size_t k = 0; k < shape.top_k; ++k) {
                const float product = weights[k] * decode(experts[k * hidden_size + h]);
                sum += product;
            }
            const float value = out[h] + sum;
            // Hardware may propagate different payloads when both operands are NaNs.
            out[h] = (std::bit_cast<std::uint32_t>(value) & 0x7fffffffu) > 0x7f800000u
                         ? std::bit_cast<float>(0x7fc00000u)
                         : value;
        }
        experts += shape.top_k * hidden_size;
        weights += shape.top_k;
        out += hidden_size;
    }
}

} // namespace

constinit const Kernels scalar{
    convert<decode_bf16>, convert<decode_fp16>, convert<encode_bf16>, convert<encode_fp16>,
    accumulate<decode_bf16>, accumulate<decode_fp16>, accumulate<identity>};

} // namespace vnni::detail
