#include "mxfp4/mxfp4.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
std::atomic<std::size_t> g_allocations{0};

void* allocate_or_throw(const std::size_t size) {
  g_allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* ptr = std::malloc(size == 0U ? 1U : size)) return ptr;
  throw std::bad_alloc();
}
} // namespace

void* operator new(const std::size_t size) { return allocate_or_throw(size); }
void* operator new[](const std::size_t size) { return allocate_or_throw(size); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, const std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, const std::size_t) noexcept { std::free(ptr); }

namespace {
using mxfp4::BlockMXFP4;
using mxfp4::kBlockValues;

void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void require_close(const float actual, const float expected, const float tolerance,
                   const char* message) {
  if (std::isinf(expected)) {
    require(std::isinf(actual) && std::signbit(actual) == std::signbit(expected), message);
  } else {
    require(std::fabs(actual - expected) <= tolerance, message);
  }
}

void test_block_size() {
  require(sizeof(BlockMXFP4) == 17U, "BlockMXFP4 is not 17 bytes");
  require(alignof(BlockMXFP4) == 1U, "BlockMXFP4 is not byte aligned");
}

void test_e2m1_patterns() {
  BlockMXFP4 block{127U, {}};
  for (std::size_t i = 0; i < 16U; ++i) {
    block.data[i] = static_cast<std::uint8_t>(i | ((15U - i) << 4U));
  }
  for (std::size_t i = 0; i < kBlockValues; ++i) {
    const std::uint8_t expected_code = static_cast<std::uint8_t>(
        (i & 1U) == 0U ? i / 2U : 15U - i / 2U);
    require_close(mxfp4::decode_value(block, i), mxfp4::e2m1_to_float(expected_code),
                  0.0F, "E2M1 pattern mismatch");
  }
  for (std::uint8_t code = 0; code < 16U; ++code) {
    require_close(mxfp4::e2m1_to_float(code),
                  (code & 8U) ? -mxfp4::kE2M1Magnitude[code & 7U]
                              : mxfp4::kE2M1Magnitude[code],
                  0.0F, "E2M1 code mismatch");
  }
}

void test_e8m0_edges() {
  require_close(mxfp4::e8m0_to_scale(0U), std::bit_cast<float>(0x00400000U), 0.0F,
                "E8M0 zero exponent mismatch");
  require_close(mxfp4::e8m0_to_scale(1U), std::ldexp(1.0F, -126), 0.0F,
                "E8M0 exponent one mismatch");
  require_close(mxfp4::e8m0_to_scale(127U), 1.0F, 0.0F, "E8M0 unity mismatch");
  require_close(mxfp4::e8m0_to_scale(254U), std::ldexp(1.0F, 127), 0.0F,
                "E8M0 high finite mismatch");
  require(std::isinf(mxfp4::e8m0_to_scale(255U)), "E8M0 overflow endpoint mismatch");
}

BlockMXFP4 make_pattern_block() {
  BlockMXFP4 block{127U, {}};
  for (std::size_t i = 0; i < 16U; ++i) {
    block.data[i] = static_cast<std::uint8_t>((i & 7U) | (((i + 1U) & 7U) << 4U));
  }
  return block;
}

void test_decode_m1_to_8() {
  constexpr std::size_t I = 32U;
  constexpr std::size_t H = 3U;
  const BlockMXFP4 block = make_pattern_block();
  std::vector<BlockMXFP4> weights(H, block);
  std::vector<float> activations(8U * I);
  for (std::size_t i = 0; i < activations.size(); ++i) {
    activations[i] = static_cast<float>((static_cast<int>(i) % 11) - 5) * 0.125F;
  }
  std::vector<float> output(8U * H, 0.0F);
  for (std::size_t M = 1U; M <= 8U; ++M) {
    std::fill(output.begin(), output.end(), 0.0F);
    mxfp4::reference_gemv(activations, weights, M, H, I, output);
    for (std::size_t m = 0; m < M; ++m) {
      for (std::size_t h = 0; h < H; ++h) {
        float expected = 0.0F;
        for (std::size_t k = 0; k < I; ++k) expected += activations[m * I + k] * mxfp4::decode_value(block, k);
        require_close(output[m * H + h], expected, 1.0e-6F, "decode GEMV mismatch");
      }
    }
  }
}

void test_prefill_m64_m128() {
  constexpr std::size_t I = 32U;
  constexpr std::size_t H = 8U;
  std::vector<float> activations(128U * I);
  for (std::size_t i = 0; i < activations.size(); ++i) activations[i] = std::sin(float(i) * 0.01F);
  std::vector<float> weights_f(H * I);
  for (std::size_t i = 0; i < weights_f.size(); ++i) weights_f[i] = std::cos(float(i) * 0.07F);
  const auto weights = mxfp4::quantize_matrix(weights_f, H, I);
  std::vector<float> output(128U * H);
  for (const std::size_t M : {64U, 128U}) {
    mxfp4::reference_gemm(activations, weights, M, H, I, output);
    for (std::size_t m = 0; m < M; ++m) {
      for (std::size_t h = 0; h < H; ++h) {
        float expected = 0.0F;
        for (std::size_t k = 0; k < I; ++k) expected += activations[m * I + k] * mxfp4::decode_value(weights[h], k);
        require_close(output[m * H + h], expected, 2.0e-5F, "prefill GEMM mismatch");
      }
    }
  }
}

void test_shape() {
  constexpr std::size_t H = 5120U;
  constexpr std::size_t I = 2304U;
  std::vector<float> input(H * I, 0.0F);
  const auto weights = mxfp4::quantize_matrix(input, H, I);
  require(weights.size() == H * (I / kBlockValues), "target shape block count mismatch");
  require(weights.front().scale == 0U, "zero target matrix scale mismatch");
  require(weights.back().data[15] == 0U, "zero target matrix data mismatch");
}

void test_zero_allocation() {
  const BlockMXFP4 block = make_pattern_block();
  const std::size_t before = g_allocations.load(std::memory_order_relaxed);
  const auto decoded = mxfp4::dequantize_block(block);
  std::vector<float> activation(kBlockValues, 1.0F);
  std::vector<BlockMXFP4> weights(1U, block);
  std::array<float, 1> output{};
  const std::size_t after_setup = g_allocations.load(std::memory_order_relaxed);
  mxfp4::reference_gemv(activation, weights, 1U, 1U, kBlockValues, output);
  require(decoded[1] != 0.0F && output[0] != 0.0F, "hot path did not execute");
  require(g_allocations.load(std::memory_order_relaxed) == after_setup,
          "hot path allocated memory");
  require(after_setup >= before, "allocation counter regressed");
}

void test_quantizer_roundtrip() {
  std::array<float, kBlockValues> values{};
  for (std::size_t i = 0; i < values.size(); ++i) {
    const std::uint8_t code = static_cast<std::uint8_t>(i & 15U);
    values[i] = mxfp4::e2m1_to_float(code) * 2.0F;
  }
  const BlockMXFP4 block = mxfp4::quantize_block(values);
  require(block.scale == 128U, "quantizer selected unexpected scale");
  const auto decoded = mxfp4::dequantize_block(block);
  for (std::size_t i = 0; i < values.size(); ++i) {
    require_close(decoded[i], values[i], 0.0F, "quantizer roundtrip mismatch");
  }
}

} // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: mxfp4_tests <case>\n";
    return 2;
  }
  try {
    const std::string_view test = argv[1];
    if (test == "block_size") test_block_size();
    else if (test == "e2m1_patterns") test_e2m1_patterns();
    else if (test == "e8m0_edges") test_e8m0_edges();
    else if (test == "decode_m1_to_8") test_decode_m1_to_8();
    else if (test == "prefill_m64_m128") test_prefill_m64_m128();
    else if (test == "shape_5120x2304") test_shape();
    else if (test == "zero_allocation") test_zero_allocation();
    else if (test == "quantizer_roundtrip") test_quantizer_roundtrip();
    else throw std::runtime_error("unknown test");
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}

