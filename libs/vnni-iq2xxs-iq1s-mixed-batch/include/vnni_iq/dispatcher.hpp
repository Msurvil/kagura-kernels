#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace vnni_iq {

inline constexpr std::size_t block_size = 256;

enum class Format { iq2_xxs, iq1_s };
enum class Backend { automatic, scalar, avx2, avx_vnni };
enum class Status { ok, invalid_format, invalid_stride, short_weights, size_overflow };

[[nodiscard]] constexpr std::size_t block_bytes(Format format) noexcept {
    switch (format) {
    case Format::iq2_xxs: return 66;
    case Format::iq1_s:   return 50;
    }
    return 0;
}

// Native Q8_K layout. The kernels need only d and qs.
struct Q8K {
    float d;
    std::int8_t qs[block_size];
    std::int16_t bsums[block_size / 16];
};
static_assert(sizeof(Q8K) == 292 && offsetof(Q8K, qs) == 4 && offsetof(Q8K, bsums) == 260);

// Weights are little-endian, with no alignment requirement. One output per row.
// Stride zero selects tightly packed rows. Padding after the final row is optional.
struct Expert {
    Format format;
    std::span<const std::byte> weights;
    std::span<float> output;
    std::size_t row_stride_bytes = 0;
};

[[nodiscard]] bool supported(Backend backend) noexcept;

class Dispatcher {
public:
    // The calling thread participates. Zero counts and unavailable backends
    // throw std::invalid_argument. Worker creation happens only here.
    explicit Dispatcher(std::size_t threads, std::size_t tile_rows = 16,
                        Backend backend = Backend::automatic);
    ~Dispatcher();
    Dispatcher(const Dispatcher&) = delete;
    Dispatcher& operator=(const Dispatcher&) = delete;

    [[nodiscard]] Backend backend() const noexcept;
    [[nodiscard]] std::size_t threads() const noexcept;

    // Synchronous, allocation-free and serialized on this dispatcher. Keep all
    // spans alive until return. Outputs must be disjoint from all other spans.
    // Each row has x.size() blocks. Empty x produces zero dot products.
    // An error leaves the entire batch untouched.
    [[nodiscard]] Status run(std::span<const Expert> experts, std::span<const Q8K> x);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace vnni_iq
