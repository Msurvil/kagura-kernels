#include "kquant/kquant.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

#if defined(__AVX2__) || (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)))
#include <immintrin.h>
#define KQUANT_INTRINSICS 1
#else
#define KQUANT_INTRINSICS 0
#endif

namespace kquant {
namespace {

constexpr std::size_t q8_bytes = 34;
constexpr std::size_t sb4_bytes = 148;
constexpr std::size_t sb6_bytes = 210;

constexpr float half_to_float(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16u;
  const std::uint32_t exponent = (h >> 10u) & 0x1fu;
  const std::uint32_t fraction = h & 0x03ffu;
  std::uint32_t bits = 0;
  if (exponent == 0) {
    if (fraction == 0) {
      bits = sign;
    } else {
      std::uint32_t mantissa = fraction;
      std::uint32_t exp = 127u - 14u;
      while ((mantissa & 0x0400u) == 0) {
        mantissa <<= 1u;
        --exp;
      }
      mantissa &= 0x03ffu;
      bits = sign | (exp << 23u) | (mantissa << 13u);
    }
  } else if (exponent == 0x1fu) {
    bits = sign | 0x7f800000u | (fraction << 13u);
  } else {
    bits = sign | ((exponent + (127u - 15u)) << 23u) | (fraction << 13u);
  }
  return std::bit_cast<float>(bits);
}

constexpr std::uint16_t float_to_half(float value) noexcept {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  const std::uint32_t sign = (bits >> 16u) & 0x8000u;
  const std::uint32_t exponent = (bits >> 23u) & 0xffu;
  const std::uint32_t fraction = bits & 0x7fffffu;
  if (exponent == 0xffu) {
    return static_cast<std::uint16_t>(sign | 0x7c00u | (fraction != 0 ? 0x0200u : 0));
  }
  const int unbiased = static_cast<int>(exponent) - 127;
  if (unbiased > 15) return static_cast<std::uint16_t>(sign | 0x7c00u);
  if (unbiased < -14) {
    if (unbiased < -24) return static_cast<std::uint16_t>(sign);
    const std::uint32_t mantissa = fraction | 0x800000u;
    const int shift = -unbiased - 14;
    const std::uint32_t rounded = (mantissa + (1u << (shift + 12))) >> (shift + 13);
    return static_cast<std::uint16_t>(sign | rounded);
  }
  const std::uint32_t half_exp = static_cast<std::uint32_t>(unbiased + 15) << 10u;
  const std::uint32_t rounded = fraction + 0x1000u;
  if ((rounded & 0x800000u) != 0) {
    const std::uint32_t next_exp = half_exp + 0x0400u;
    return static_cast<std::uint16_t>(sign | next_exp);
  }
  return static_cast<std::uint16_t>(sign | half_exp | (rounded >> 13u));
}

void put_u16(std::byte* destination, std::uint16_t value) noexcept {
  destination[0] = static_cast<std::byte>(value & 0xffu);
  destination[1] = static_cast<std::byte>(value >> 8u);
}

std::uint16_t get_u16(const std::byte* source) noexcept {
  return static_cast<std::uint16_t>(std::to_integer<unsigned>(source[0]) |
                                    (std::to_integer<unsigned>(source[1]) << 8u));
}

int rounded_int(float value) noexcept {
  return static_cast<int>(std::lrintf(value));
}

int clamp_int(int value, int lower, int upper) noexcept {
  return std::max(lower, std::min(upper, value));
}

float weight_at(std::span<const float> importance, std::size_t index) noexcept {
  if (importance.empty()) return 1.0f;
  const float w = importance[index];
  return w > 0.0f && std::isfinite(w) ? w : 0.0f;
}

float absmax_scalar(std::span<const float> values) noexcept {
  float maximum = 0.0f;
  for (float value : values) maximum = std::max(maximum, std::fabs(value));
  return maximum;
}

float absmax_avx2(std::span<const float> values) noexcept {
#if KQUANT_INTRINSICS
  std::size_t index = 0;
  __m256 maximum = _mm256_setzero_ps();
  for (; index + 8 <= values.size(); index += 8) {
    const __m256 input = _mm256_loadu_ps(values.data() + index);
    maximum = _mm256_max_ps(maximum, _mm256_andnot_ps(_mm256_set1_ps(-0.0f), input));
  }
  alignas(32) float lanes[8];
  _mm256_store_ps(lanes, maximum);
  float result = 0.0f;
  for (float lane : lanes) result = std::max(result, lane);
  for (; index < values.size(); ++index) result = std::max(result, std::fabs(values[index]));
  return result;
#else
  return absmax_scalar(values);
#endif
}

std::pair<float, float> minmax_avx2(std::span<const float> values) noexcept {
#if KQUANT_INTRINSICS
  std::size_t index = 0;
  __m256 minimum = _mm256_set1_ps(std::numeric_limits<float>::infinity());
  __m256 maximum = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
  for (; index + 8 <= values.size(); index += 8) {
    const __m256 input = _mm256_loadu_ps(values.data() + index);
    minimum = _mm256_min_ps(minimum, input);
    maximum = _mm256_max_ps(maximum, input);
  }
  alignas(32) float min_lanes[8];
  alignas(32) float max_lanes[8];
  _mm256_store_ps(min_lanes, minimum);
  _mm256_store_ps(max_lanes, maximum);
  float low = std::numeric_limits<float>::infinity();
  float high = -std::numeric_limits<float>::infinity();
  for (std::size_t i = 0; i < 8; ++i) {
    low = std::min(low, min_lanes[i]);
    high = std::max(high, max_lanes[i]);
  }
  for (; index < values.size(); ++index) {
    low = std::min(low, values[index]);
    high = std::max(high, values[index]);
  }
  return {low, high};
#else
  float low = values[0];
  float high = values[0];
  for (float value : values) {
    low = std::min(low, value);
    high = std::max(high, value);
  }
  return {low, high};
#endif
}

float symmetric_scale(std::span<const float> values, std::span<const float> importance,
                      bool refine, bool use_avx2, int q_limit = 127) noexcept {
  const float maximum = use_avx2 ? absmax_avx2(values) : absmax_scalar(values);
  float scale = maximum / static_cast<float>(q_limit);
  if (!refine || scale == 0.0f) return scale;
  for (int iteration = 0; iteration < 3; ++iteration) {
    double numerator = 0.0;
    double denominator = 0.0;
    for (std::size_t i = 0; i < values.size(); ++i) {
      const int q = clamp_int(rounded_int(values[i] / scale), -q_limit, q_limit);
      const double weight = static_cast<double>(weight_at(importance, i));
      numerator += weight * static_cast<double>(values[i]) * static_cast<double>(q);
      denominator += weight * static_cast<double>(q) * static_cast<double>(q);
    }
    if (denominator == 0.0) break;
    const float candidate = static_cast<float>(numerator / denominator);
    if (candidate > 0.0f && std::isfinite(candidate)) scale = candidate;
  }
  return scale;
}

void encode_q8_block(const float* input, std::byte* output, std::span<const float> importance,
                     bool refine, bool use_avx2) noexcept {
  const std::span<const float> values(input, 32);
  const float scale = symmetric_scale(values, importance, refine, use_avx2);
  put_u16(output, float_to_half(scale));
  for (std::size_t i = 0; i < 32; ++i) {
    const int q = scale == 0.0f ? 0 : clamp_int(rounded_int(input[i] / scale), -127, 127);
    output[2 + i] = static_cast<std::byte>(static_cast<std::int8_t>(q));
  }
}

void encode_q8(std::span<const float> input, std::span<std::byte> output,
               const EncodeOptions& options, bool use_avx2) noexcept {
  for (std::size_t offset = 0; offset < input.size(); offset += 32) {
    std::span<const float> weights = options.importance.empty()
        ? std::span<const float>{}
        : options.importance.subspan(offset, 32);
    encode_q8_block(input.data() + offset, output.data() + offset / 32 * q8_bytes,
                    weights, options.mse_refine, use_avx2);
  }
}

struct Sub4 {
  float scale = 0.0f;
  float minimum = 0.0f;
};

Sub4 asymmetric_parameters(std::span<const float> values, std::span<const float> importance,
                           bool refine, bool use_avx2) noexcept {
  const auto bounds = use_avx2 ? minmax_avx2(values) : std::pair<float, float>{
      *std::min_element(values.begin(), values.end()), *std::max_element(values.begin(), values.end())};
  float minimum = bounds.first;
  float maximum = bounds.second;
  float scale = (maximum - minimum) / 15.0f;
  if (!refine || scale == 0.0f) return {scale, minimum};
  for (int iteration = 0; iteration < 3; ++iteration) {
    double sw = 0.0;
    double sx = 0.0;
    double sq = 0.0;
    double sxq = 0.0;
    double sqq = 0.0;
    for (std::size_t i = 0; i < values.size(); ++i) {
      const int q = clamp_int(rounded_int((values[i] - minimum) / scale), 0, 15);
      const double w = static_cast<double>(weight_at(importance, i));
      const double x = static_cast<double>(values[i]);
      const double qd = static_cast<double>(q);
      sw += w;
      sx += w * x;
      sq += w * qd;
      sxq += w * x * qd;
      sqq += w * qd * qd;
    }
    const double denominator = sw * sqq - sq * sq;
    if (denominator <= 0.0) break;
    const double candidate_scale = (sw * sxq - sq * sx) / denominator;
    const double candidate_min = (sx - candidate_scale * sq) / sw;
    if (candidate_scale > 0.0 && std::isfinite(candidate_scale) && std::isfinite(candidate_min)) {
      scale = static_cast<float>(candidate_scale);
      minimum = static_cast<float>(candidate_min);
    }
  }
  return {scale, minimum};
}

void encode_sb4_super(std::span<const float> input, std::byte* output,
                      std::span<const float> importance, bool refine, bool use_avx2) noexcept {
  std::array<Sub4, 8> parameters{};
  float maximum_scale = 0.0f;
  float maximum_minimum = 0.0f;
  for (std::size_t sub = 0; sub < 8; ++sub) {
    const auto values = input.subspan(sub * 32, 32);
    const auto weights = importance.empty() ? std::span<const float>{} : importance.subspan(sub * 32, 32);
    parameters[sub] = asymmetric_parameters(values, weights, refine, use_avx2);
    maximum_scale = std::max(maximum_scale, parameters[sub].scale);
    maximum_minimum = std::max(maximum_minimum, std::fabs(parameters[sub].minimum));
  }
  const float d = maximum_scale / 127.0f;
  const float dmin = maximum_minimum / 127.0f;
  put_u16(output, float_to_half(d));
  put_u16(output + 2, float_to_half(dmin));
  for (std::size_t sub = 0; sub < 8; ++sub) {
    const int qscale = d == 0.0f ? 0 : clamp_int(rounded_int(parameters[sub].scale / d), 0, 127);
    const int qmin = dmin == 0.0f ? 0 : clamp_int(rounded_int(parameters[sub].minimum / dmin), -127, 127);
    output[4 + sub] = static_cast<std::byte>(static_cast<std::int8_t>(qscale));
    output[12 + sub] = static_cast<std::byte>(static_cast<std::int8_t>(qmin));
  }
  for (std::size_t sub = 0; sub < 8; ++sub) {
    const int qscale = static_cast<std::int8_t>(std::to_integer<unsigned>(output[4 + sub]));
    const int qmin = static_cast<std::int8_t>(std::to_integer<unsigned>(output[12 + sub]));
    const float scale = d * static_cast<float>(qscale);
    const float minimum = dmin * static_cast<float>(qmin);
    for (std::size_t j = 0; j < 32; j += 2) {
      const auto quantize = [&](std::size_t index) noexcept {
        return scale == 0.0f ? 0 : clamp_int(rounded_int((input[sub * 32 + index] - minimum) / scale), 0, 15);
      };
      const int low = quantize(j);
      const int high = quantize(j + 1);
      output[20 + sub * 16 + j / 2] = static_cast<std::byte>(low | (high << 4));
    }
  }
}

void encode_sb4(std::span<const float> input, std::span<std::byte> output,
                const EncodeOptions& options, bool use_avx2) noexcept {
  for (std::size_t offset = 0; offset < input.size(); offset += 256) {
    const auto weights = options.importance.empty() ? std::span<const float>{} : options.importance.subspan(offset, 256);
    encode_sb4_super(input.subspan(offset, 256), output.data() + offset / 256 * sb4_bytes,
                     weights, options.mse_refine, use_avx2);
  }
}

void encode_sb6_super(std::span<const float> input, std::byte* output,
                      std::span<const float> importance, bool refine, bool use_avx2) noexcept {
  std::array<float, 16> scales{};
  float maximum_scale = 0.0f;
  for (std::size_t sub = 0; sub < 16; ++sub) {
    const auto values = input.subspan(sub * 16, 16);
    const auto weights = importance.empty() ? std::span<const float>{} : importance.subspan(sub * 16, 16);
    scales[sub] = symmetric_scale(values, weights, refine, use_avx2, 31);
    maximum_scale = std::max(maximum_scale, scales[sub]);
  }
  const float d = maximum_scale / 127.0f;
  put_u16(output, float_to_half(d));
  for (std::size_t sub = 0; sub < 16; ++sub) {
    const int qscale = d == 0.0f ? 0 : clamp_int(rounded_int(scales[sub] / d), 0, 127);
    output[2 + sub] = static_cast<std::byte>(static_cast<std::uint8_t>(qscale));
  }
  std::uint32_t bit_buffer = 0;
  unsigned bits = 0;
  std::size_t byte_index = 18;
  for (std::size_t sub = 0; sub < 16; ++sub) {
    const int qscale = std::to_integer<unsigned>(output[2 + sub]);
    const float scale = d * static_cast<float>(qscale);
    for (std::size_t j = 0; j < 16; ++j) {
      const int q = scale == 0.0f ? 0 : clamp_int(rounded_int(input[sub * 16 + j] / scale), -32, 31);
      bit_buffer |= static_cast<std::uint32_t>(q + 32) << bits;
      bits += 6;
      while (bits >= 8) {
        output[byte_index++] = static_cast<std::byte>(bit_buffer & 0xffu);
        bit_buffer >>= 8u;
        bits -= 8;
      }
    }
  }
  if (bits != 0) output[byte_index] = static_cast<std::byte>(bit_buffer & 0xffu);
}

void encode_sb6(std::span<const float> input, std::span<std::byte> output,
                const EncodeOptions& options, bool use_avx2) noexcept {
  for (std::size_t offset = 0; offset < input.size(); offset += 256) {
    const auto weights = options.importance.empty() ? std::span<const float>{} : options.importance.subspan(offset, 256);
    encode_sb6_super(input.subspan(offset, 256), output.data() + offset / 256 * sb6_bytes,
                     weights, options.mse_refine, use_avx2);
  }
}

bool valid_encode_args(Format format, std::span<const float> input, std::span<std::byte> output,
                       const EncodeOptions& options) noexcept {
  const std::size_t unit = block_size(format);
  if (unit == 0 || input.empty() || input.size() % unit != 0 || output.size() < encoded_size(format, input.size())) return false;
  return options.importance.empty() || options.importance.size() == input.size();
}

bool valid_decode_args(Format format, std::span<const std::byte> encoded, std::span<float> output) noexcept {
  const std::size_t unit = block_size(format);
  return unit != 0 && !output.empty() && output.size() % unit == 0 && encoded.size() >= encoded_size(format, output.size());
}

void decode_q8_scalar(std::span<const std::byte> encoded, std::span<float> output) noexcept {
  for (std::size_t block = 0; block < output.size() / 32; ++block) {
    const std::byte* source = encoded.data() + block * q8_bytes;
    const float scale = half_to_float(get_u16(source));
    for (std::size_t i = 0; i < 32; ++i) {
      const auto q = static_cast<std::int8_t>(std::to_integer<unsigned>(source[2 + i]));
      output[block * 32 + i] = scale * static_cast<float>(q);
    }
  }
}

void decode_sb4_scalar(std::span<const std::byte> encoded, std::span<float> output) noexcept {
  for (std::size_t block = 0; block < output.size() / 256; ++block) {
    const std::byte* source = encoded.data() + block * sb4_bytes;
    const float d = half_to_float(get_u16(source));
    const float dmin = half_to_float(get_u16(source + 2));
    for (std::size_t sub = 0; sub < 8; ++sub) {
      const float scale = d * static_cast<float>(static_cast<std::int8_t>(std::to_integer<unsigned>(source[4 + sub])));
      const float minimum = dmin * static_cast<float>(static_cast<std::int8_t>(std::to_integer<unsigned>(source[12 + sub])));
      for (std::size_t j = 0; j < 32; ++j) {
        const unsigned packed = std::to_integer<unsigned>(source[20 + sub * 16 + j / 2]);
        const unsigned q = (j & 1u) == 0 ? packed & 0x0fu : packed >> 4u;
        output[block * 256 + sub * 32 + j] = minimum + scale * static_cast<float>(q);
      }
    }
  }
}

void decode_sb6_scalar(std::span<const std::byte> encoded, std::span<float> output) noexcept {
  for (std::size_t block = 0; block < output.size() / 256; ++block) {
    const std::byte* source = encoded.data() + block * sb6_bytes;
    const float d = half_to_float(get_u16(source));
    std::size_t byte_index = 18;
    std::uint32_t bit_buffer = 0;
    unsigned bits = 0;
    for (std::size_t sub = 0; sub < 16; ++sub) {
      const float scale = d * static_cast<float>(std::to_integer<unsigned>(source[2 + sub]));
      for (std::size_t j = 0; j < 16; ++j) {
        while (bits < 6) {
          bit_buffer |= static_cast<std::uint32_t>(std::to_integer<unsigned>(source[byte_index++])) << bits;
          bits += 8;
        }
        const int q = static_cast<int>(bit_buffer & 0x3fu) - 32;
        bit_buffer >>= 6u;
        bits -= 6;
        output[block * 256 + sub * 16 + j] = scale * static_cast<float>(q);
      }
    }
  }
}

#if KQUANT_INTRINSICS
void decode_sb4_avx2(std::span<const std::byte> encoded, std::span<float> output) noexcept {
  for (std::size_t block = 0; block < output.size() / 256; ++block) {
    const std::byte* source = encoded.data() + block * sb4_bytes;
    const float d = half_to_float(get_u16(source));
    const float dmin = half_to_float(get_u16(source + 2));
    for (std::size_t sub = 0; sub < 8; ++sub) {
      const float scale = d * static_cast<float>(static_cast<std::int8_t>(std::to_integer<unsigned>(source[4 + sub])));
      const float minimum = dmin * static_cast<float>(static_cast<std::int8_t>(std::to_integer<unsigned>(source[12 + sub])));
      const __m256 scale_vector = _mm256_set1_ps(scale);
      const __m256 minimum_vector = _mm256_set1_ps(minimum);
      alignas(32) float quantized[8];
      for (std::size_t j = 0; j < 32; j += 8) {
        for (std::size_t lane = 0; lane < 8; ++lane) {
          const unsigned packed = std::to_integer<unsigned>(source[20 + sub * 16 + (j + lane) / 2]);
          quantized[lane] = static_cast<float>((((j + lane) & 1u) == 0) ? packed & 0x0fu : packed >> 4u);
        }
        const __m256 result = _mm256_add_ps(minimum_vector, _mm256_mul_ps(scale_vector, _mm256_load_ps(quantized)));
        _mm256_storeu_ps(output.data() + block * 256 + sub * 32 + j, result);
      }
    }
  }
}

void decode_sb6_avx2(std::span<const std::byte> encoded, std::span<float> output) noexcept {
  for (std::size_t block = 0; block < output.size() / 256; ++block) {
    const std::byte* source = encoded.data() + block * sb6_bytes;
    const float d = half_to_float(get_u16(source));
    std::size_t byte_index = 18;
    std::uint32_t bit_buffer = 0;
    unsigned bits = 0;
    for (std::size_t sub = 0; sub < 16; ++sub) {
      const __m256 scale_vector = _mm256_set1_ps(d * static_cast<float>(std::to_integer<unsigned>(source[2 + sub])));
      alignas(32) float quantized[8];
      for (std::size_t j = 0; j < 16; j += 8) {
        for (std::size_t lane = 0; lane < 8; ++lane) {
          while (bits < 6) {
            bit_buffer |= static_cast<std::uint32_t>(std::to_integer<unsigned>(source[byte_index++])) << bits;
            bits += 8;
          }
          quantized[lane] = static_cast<float>(static_cast<int>(bit_buffer & 0x3fu) - 32);
          bit_buffer >>= 6u;
          bits -= 6;
        }
        const __m256 result = _mm256_mul_ps(scale_vector, _mm256_load_ps(quantized));
        _mm256_storeu_ps(output.data() + block * 256 + sub * 16 + j, result);
      }
    }
  }
}
#endif

}  // namespace

bool avx2_available() noexcept {
#if defined(__AVX2__)
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_cpu_supports("avx2") != 0;
#else
  return true;
#endif
#else
  return false;
#endif
}

bool encode_scalar(Format format, std::span<const float> input, std::span<std::byte> output,
                   EncodeOptions options) noexcept {
  if (!valid_encode_args(format, input, output, options)) return false;
  switch (format) {
    case Format::q8_0: encode_q8(input, output, options, false); break;
    case Format::sb4: encode_sb4(input, output, options, false); break;
    case Format::sb6: encode_sb6(input, output, options, false); break;
  }
  return true;
}

bool encode_avx2(Format format, std::span<const float> input, std::span<std::byte> output,
                 EncodeOptions options) noexcept {
  if (!valid_encode_args(format, input, output, options)) return false;
  const bool use_avx2 = avx2_available();
  switch (format) {
    case Format::q8_0: encode_q8(input, output, options, use_avx2); break;
    case Format::sb4: encode_sb4(input, output, options, use_avx2); break;
    case Format::sb6: encode_sb6(input, output, options, use_avx2); break;
  }
  return true;
}

bool encode(Format format, std::span<const float> input, std::span<std::byte> output,
            EncodeOptions options) noexcept {
  if (options.path == Path::scalar) return encode_scalar(format, input, output, options);
  if (options.path == Path::avx2) return encode_avx2(format, input, output, options);
  return avx2_available() ? encode_avx2(format, input, output, options)
                          : encode_scalar(format, input, output, options);
}

bool decode_scalar(Format format, std::span<const std::byte> encoded, std::span<float> output) noexcept {
  if (!valid_decode_args(format, encoded, output)) return false;
  switch (format) {
    case Format::q8_0: decode_q8_scalar(encoded, output); break;
    case Format::sb4: decode_sb4_scalar(encoded, output); break;
    case Format::sb6: decode_sb6_scalar(encoded, output); break;
  }
  return true;
}

bool decode_avx2(Format format, std::span<const std::byte> encoded, std::span<float> output) noexcept {
  if (!valid_decode_args(format, encoded, output)) return false;
#if KQUANT_INTRINSICS
  if (format == Format::q8_0 && avx2_available()) {
    for (std::size_t block = 0; block < output.size() / 32; ++block) {
      const std::byte* source = encoded.data() + block * q8_bytes;
      const float scale = half_to_float(get_u16(source));
      const __m256 scale_vector = _mm256_set1_ps(scale);
      for (std::size_t i = 0; i < 32; i += 8) {
        const auto* q = reinterpret_cast<const std::int8_t*>(source + 2 + i);
        const __m128i packed = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q));
        const __m256i widened = _mm256_cvtepi8_epi32(packed);
        const __m256 values = _mm256_mul_ps(_mm256_cvtepi32_ps(widened), scale_vector);
        _mm256_storeu_ps(output.data() + block * 32 + i, values);
      }
    }
    return true;
  }
#endif
#if KQUANT_INTRINSICS
  if (avx2_available()) {
    if (format == Format::sb4) {
      decode_sb4_avx2(encoded, output);
      return true;
    }
    if (format == Format::sb6) {
      decode_sb6_avx2(encoded, output);
      return true;
    }
  }
#endif
  switch (format) {
    case Format::q8_0: decode_q8_scalar(encoded, output); break;
    case Format::sb4: decode_sb4_scalar(encoded, output); break;
    case Format::sb6: decode_sb6_scalar(encoded, output); break;
  }
  return true;
}

bool decode(Format format, std::span<const std::byte> encoded, std::span<float> output,
            Path path) noexcept {
  if (path == Path::scalar) return decode_scalar(format, encoded, output);
  if (path == Path::avx2) return decode_avx2(format, encoded, output);
  return avx2_available() ? decode_avx2(format, encoded, output)
                          : decode_scalar(format, encoded, output);
}

SqnrReport audit(Format format, std::span<const float> original,
                 std::span<const std::byte> encoded, std::span<float> scratch,
                 Path path) noexcept {
  SqnrReport report{};
  if (original.empty() || original.size() != scratch.size() || !decode(format, encoded, scratch, path)) return report;
  double signal = 0.0;
  double error = 0.0;
  double dot = 0.0;
  double original_norm = 0.0;
  double decoded_norm = 0.0;
  double maximum = 0.0;
  for (std::size_t i = 0; i < original.size(); ++i) {
    const double source = static_cast<double>(original[i]);
    const double reconstructed = static_cast<double>(scratch[i]);
    const double difference = source - reconstructed;
    signal += source * source;
    error += difference * difference;
    dot += source * reconstructed;
    original_norm += source * source;
    decoded_norm += reconstructed * reconstructed;
    maximum = std::max(maximum, std::fabs(difference));
  }
  report.bpw = bits_per_weight(format);
  report.rmse = std::sqrt(error / static_cast<double>(original.size()));
  report.max_abs_err = maximum;
  report.sqnr_db = error == 0.0 ? std::numeric_limits<double>::infinity()
                               : 10.0 * std::log10(signal / error);
  report.cosine = (original_norm == 0.0 || decoded_norm == 0.0)
      ? 0.0 : dot / std::sqrt(original_norm * decoded_norm);
  return report;
}

AuditSet audit_all(std::span<const float> original, std::span<float> scratch,
                   std::span<std::byte> q8_storage, std::span<std::byte> sb4_storage,
                   std::span<std::byte> sb6_storage, EncodeOptions options) noexcept {
  AuditSet reports{};
  if (original.empty() || scratch.size() != original.size() ||
      q8_storage.size() < encoded_size(Format::q8_0, original.size()) ||
      sb4_storage.size() < encoded_size(Format::sb4, original.size()) ||
      sb6_storage.size() < encoded_size(Format::sb6, original.size())) return reports;
  options.path = options.path == Path::automatic ? Path::automatic : options.path;
  encode(Format::q8_0, original, q8_storage, options);
  encode(Format::sb4, original, sb4_storage, options);
  encode(Format::sb6, original, sb6_storage, options);
  reports.q8_0 = audit(Format::q8_0, original, q8_storage, scratch, options.path);
  reports.sb4 = audit(Format::sb4, original, sb4_storage, scratch, options.path);
  reports.sb6 = audit(Format::sb6, original, sb6_storage, scratch, options.path);
  return reports;
}

}  // namespace kquant
