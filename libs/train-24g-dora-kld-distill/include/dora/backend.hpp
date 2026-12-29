#pragma once

namespace dora {

enum class Backend { automatic, scalar, avx2 };

// Includes CPU and operating system support for AVX2 and FMA.
[[nodiscard]] bool avx2_available() noexcept;

} // namespace dora
