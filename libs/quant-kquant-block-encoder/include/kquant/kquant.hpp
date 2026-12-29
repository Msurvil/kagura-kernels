#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace kquant {

enum class Format : std::uint8_t { q8_0, sb4, sb6 };
enum class Path : std::uint8_t { automatic, scalar, avx2 };

struct EncodeOptions {
  bool mse_refine = false;
  std::span<const float> importance{};
  Path path = Path::automatic;
};

struct SqnrReport {
  double bpw = 0.0;
  double sqnr_db = 0.0;
  double rmse = 0.0;
  double max_abs_err = 0.0;
  double cosine = 0.0;
};

struct AuditSet {
  SqnrReport q8_0{};
  SqnrReport sb4{};
  SqnrReport sb6{};
};

[[nodiscard]] constexpr std::size_t block_size(Format format) noexcept {
  switch (format) {
    case Format::q8_0: return 32;
    case Format::sb4: return 256;
    case Format::sb6: return 256;
  }
  return 0;
}

[[nodiscard]] constexpr std::size_t encoded_size(Format format, std::size_t count) noexcept {
  const std::size_t unit = block_size(format);
  if (unit == 0 || count == 0 || count % unit != 0) return 0;
  switch (format) {
    case Format::q8_0: return count / 32 * 34;
    case Format::sb4: return count / 256 * 148;
    case Format::sb6: return count / 256 * 210;
  }
  return 0;
}

[[nodiscard]] constexpr double bits_per_weight(Format format) noexcept {
  switch (format) {
    case Format::q8_0: return 8.5;
    case Format::sb4: return 4.625;
    case Format::sb6: return 6.5625;
  }
  return 0.0;
}

[[nodiscard]] bool avx2_available() noexcept;

bool encode(Format format, std::span<const float> input, std::span<std::byte> output,
            EncodeOptions options = {}) noexcept;
bool encode_scalar(Format format, std::span<const float> input, std::span<std::byte> output,
                   EncodeOptions options = {}) noexcept;
bool encode_avx2(Format format, std::span<const float> input, std::span<std::byte> output,
                 EncodeOptions options = {}) noexcept;
bool decode(Format format, std::span<const std::byte> encoded, std::span<float> output,
            Path path = Path::automatic) noexcept;
bool decode_scalar(Format format, std::span<const std::byte> encoded, std::span<float> output) noexcept;
bool decode_avx2(Format format, std::span<const std::byte> encoded, std::span<float> output) noexcept;

SqnrReport audit(Format format, std::span<const float> original,
                 std::span<const std::byte> encoded, std::span<float> scratch,
                 Path path = Path::automatic) noexcept;
AuditSet audit_all(std::span<const float> original, std::span<float> scratch,
                   std::span<std::byte> q8_storage, std::span<std::byte> sb4_storage,
                   std::span<std::byte> sb6_storage, EncodeOptions options = {}) noexcept;

}  // namespace kquant
