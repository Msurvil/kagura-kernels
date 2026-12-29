#include "kquant/kquant.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <new>
#include <random>
#include <string_view>
#include <vector>

namespace {

std::atomic<std::size_t> allocation_count{0};

void* allocate_or_throw(std::size_t size) {
  if (void* pointer = std::malloc(size == 0 ? 1 : size)) return pointer;
  throw std::bad_alloc();
}

}  // namespace

void* operator new(std::size_t size) { ++allocation_count; return allocate_or_throw(size); }
void* operator new[](std::size_t size) { ++allocation_count; return allocate_or_throw(size); }
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }

namespace test_kquant {

bool check(bool condition, const char* message) {
  if (!condition) std::cerr << "FAIL: " << message << '\n';
  return condition;
}

std::vector<float> make_values(std::size_t count) {
  std::vector<float> values(count);
  std::mt19937 generator(20261229u);
  std::normal_distribution<float> distribution(0.0f, 1.0f);
  for (std::size_t i = 0; i < count; ++i) {
    const float trend = 0.25f * std::sin(static_cast<float>(i) * 0.031f);
    values[i] = distribution(generator) + trend;
  }
  return values;
}

bool test_q8() {
  const auto values = make_values(64);
  std::vector<std::byte> encoded(kquant::encoded_size(kquant::Format::q8_0, values.size()));
  std::vector<float> decoded(values.size());
  const bool encoded_ok = kquant::encode_scalar(kquant::Format::q8_0, values, encoded);
  const bool decoded_ok = kquant::decode_scalar(kquant::Format::q8_0, encoded, decoded);
  double error = 0.0;
  for (std::size_t i = 0; i < values.size(); ++i) error += std::pow(values[i] - decoded[i], 2.0);
  return check(encoded_ok && decoded_ok, "Q8 encode/decode status") &&
         check(error / static_cast<double>(values.size()) < 0.001, "Q8 reconstruction error") &&
         check(kquant::encoded_size(kquant::Format::q8_0, values.size()) == 68, "Q8 size");
}

bool test_sb4_sb6() {
  auto values = make_values(512);
  for (std::size_t i = 0; i < values.size(); ++i) values[i] += 0.15f * static_cast<float>(i % 17);
  std::vector<float> decoded(values.size());
  bool result = true;
  for (const auto format : {kquant::Format::sb4, kquant::Format::sb6}) {
    std::vector<std::byte> encoded(kquant::encoded_size(format, values.size()));
    result = kquant::encode_scalar(format, values, encoded) &&
             kquant::decode_scalar(format, encoded, decoded) && result;
    const auto report = kquant::audit(format, values, encoded, decoded);
    result = check(report.rmse < 0.35, "packed format RMSE") && result;
  }
  return check(result, "SB4/SB6 encode/decode status");
}

bool test_parity() {
  const auto values = make_values(512);
  bool result = true;
  for (const auto format : {kquant::Format::q8_0, kquant::Format::sb4, kquant::Format::sb6}) {
    std::vector<std::byte> scalar(kquant::encoded_size(format, values.size()));
    std::vector<std::byte> vectorized(scalar.size());
    std::vector<float> scalar_decoded(values.size());
    std::vector<float> vector_decoded(values.size());
    result = kquant::encode_scalar(format, values, scalar) &&
             kquant::encode_avx2(format, values, vectorized) &&
             kquant::decode_scalar(format, scalar, scalar_decoded) &&
             kquant::decode_avx2(format, vectorized, vector_decoded) && result;
    result = check(std::memcmp(scalar.data(), vectorized.data(), scalar.size()) == 0, "scalar/AVX2 bytes") && result;
    result = check(std::memcmp(scalar_decoded.data(), vector_decoded.data(), values.size() * sizeof(float)) == 0,
                   "scalar/AVX2 decoded bits") && result;
  }
  return result;
}

bool test_edge() {
  std::vector<float> values(256, 0.0f);
  std::vector<float> decoded(values.size());
  bool result = true;
  for (const auto format : {kquant::Format::q8_0, kquant::Format::sb4, kquant::Format::sb6}) {
    std::vector<std::byte> encoded(kquant::encoded_size(format, values.size()));
    result = kquant::encode(format, values, encoded) && kquant::decode(format, encoded, decoded) && result;
    result = check(std::all_of(decoded.begin(), decoded.end(), [](float value) { return value == 0.0f; }),
                   "zero tensor") && result;
  }
  values.front() = 1000.0f;
  values.back() = -1000.0f;
  std::vector<std::byte> encoded(kquant::encoded_size(kquant::Format::sb6, values.size()));
  result = kquant::encode(kquant::Format::sb6, values, encoded) && result;
  return result;
}

bool test_weighting() {
  std::vector<float> values(32);
  std::vector<float> importance(32, 1.0f);
  for (std::size_t i = 0; i < values.size(); ++i) values[i] = (i < 8 ? 0.04f : 1.0f) * static_cast<float>(i + 1);
  std::fill(importance.begin(), importance.begin() + 8, 100.0f);
  std::vector<std::byte> plain(kquant::encoded_size(kquant::Format::q8_0, values.size()));
  std::vector<std::byte> weighted(plain.size());
  kquant::EncodeOptions refined{};
  refined.mse_refine = true;
  refined.importance = importance;
  const bool status = kquant::encode_scalar(kquant::Format::q8_0, values, plain, refined) &&
                      kquant::encode_scalar(kquant::Format::q8_0, values, weighted);
  return check(status, "weighted encode status") &&
         check(std::memcmp(plain.data(), weighted.data(), plain.size()) != 0, "weighted refinement changes scale");
}

bool test_audit() {
  const auto values = make_values(1024);
  std::vector<float> scratch(values.size());
  std::vector<std::byte> q8(kquant::encoded_size(kquant::Format::q8_0, values.size()));
  std::vector<std::byte> sb4(kquant::encoded_size(kquant::Format::sb4, values.size()));
  std::vector<std::byte> sb6(kquant::encoded_size(kquant::Format::sb6, values.size()));
  const auto reports = kquant::audit_all(values, scratch, q8, sb4, sb6);
  return check(reports.q8_0.bpw > reports.sb6.bpw && reports.sb6.bpw > reports.sb4.bpw, "bpw table") &&
         check(reports.q8_0.sqnr_db > reports.sb6.sqnr_db && reports.sb6.sqnr_db > reports.sb4.sqnr_db,
               "strict SQNR ordering") &&
         check(reports.q8_0.cosine > 0.99 && reports.sb6.cosine > 0.98, "cosine audit");
}

bool test_alloc() {
  const auto values = make_values(512);
  std::vector<std::byte> q8(kquant::encoded_size(kquant::Format::q8_0, values.size()));
  std::vector<std::byte> sb4(kquant::encoded_size(kquant::Format::sb4, values.size()));
  std::vector<std::byte> sb6(kquant::encoded_size(kquant::Format::sb6, values.size()));
  allocation_count.store(0);
  const bool status = kquant::encode_scalar(kquant::Format::q8_0, values, q8) &&
                      kquant::encode_scalar(kquant::Format::sb4, values, sb4) &&
                      kquant::encode_avx2(kquant::Format::sb6, values, sb6);
  return check(status, "allocation test encode status") && check(allocation_count.load() == 0, "zero hot-path allocations");
}

bool test_boundary() {
  std::array<float, 31> values{};
  std::array<std::byte, 64> bytes{};
  return check(kquant::encoded_size(kquant::Format::q8_0, values.size()) == 0, "non-block size") &&
         check(!kquant::encode(kquant::Format::q8_0, values, bytes), "reject short input") &&
         check(!kquant::decode(kquant::Format::q8_0, bytes, values), "reject short output") &&
         check(kquant::encoded_size(kquant::Format::sb4, 0) == 0, "empty size");
}

}  // namespace test_kquant

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::string_view mode(argv[1]);
  if (mode == "q8") return test_kquant::test_q8() ? 0 : 1;
  if (mode == "sb4_sb6") return test_kquant::test_sb4_sb6() ? 0 : 1;
  if (mode == "parity") return test_kquant::test_parity() ? 0 : 1;
  if (mode == "edge") return test_kquant::test_edge() ? 0 : 1;
  if (mode == "weighting") return test_kquant::test_weighting() ? 0 : 1;
  if (mode == "audit") return test_kquant::test_audit() ? 0 : 1;
  if (mode == "alloc") return test_kquant::test_alloc() ? 0 : 1;
  if (mode == "boundary") return test_kquant::test_boundary() ? 0 : 1;
  return 2;
}
