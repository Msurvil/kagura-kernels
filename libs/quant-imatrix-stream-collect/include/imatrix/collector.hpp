#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace imatrix {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

enum class Backend { automatic, scalar, avx2 };
enum class Summation { exact, fp64 };

struct Options {
    Summation summation = Summation::exact;
    bool variance = false;
    bool max_abs = false;

    bool operator==(const Options&) const = default;
};

[[nodiscard]] bool avx2_available() noexcept;

[[nodiscard]] constexpr float from_bf16(std::uint16_t bits) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

struct Diagnostics {
    std::vector<std::size_t> dead_channels;
    double max_to_median = 0;

    [[nodiscard]] bool extreme_dynamic_range() const noexcept { return max_to_median > 1000; }
};

namespace detail {
// A nonnegative sum of FP32 squares in units of 2^-298, least significant word first.
struct ExactSum {
    std::array<std::uint64_t, 10> words{};
    void add(double subtotal) noexcept;
    void merge(const ExactSum& other) noexcept;
    [[nodiscard]] double rounded() const noexcept;
};
struct Codec;
} // namespace detail

class Tensor {
public:
    static constexpr std::uint64_t max_tokens = std::uint64_t{1} << 53;
    explicit Tensor(std::size_t channels, Options options = {});

    // Contiguous token-major rows. Each call may use a different backend.
    void add(std::span<const float> batch, Backend backend = Backend::automatic);
    void add_bf16(std::span<const std::uint16_t> batch, Backend backend = Backend::automatic);
    void merge(const Tensor& other);

    [[nodiscard]] std::size_t channels() const noexcept { return sums_.size(); }
    [[nodiscard]] double n_tokens() const noexcept { return tokens_; }
    [[nodiscard]] Options options() const noexcept { return options_; }
    [[nodiscard]] std::span<const double> sum_sq() const noexcept { return sums_; }
    [[nodiscard]] std::span<const double> mean() const noexcept { return means_; }
    [[nodiscard]] std::span<const double> m2() const noexcept { return m2_; }
    [[nodiscard]] std::span<const double> max_abs() const noexcept { return peaks_; }
    [[nodiscard]] double importance(std::size_t channel) const;
    [[nodiscard]] double variance(std::size_t channel) const;
    [[nodiscard]] Diagnostics diagnose() const;

private:
    friend class Collector;
    friend struct detail::Codec;
    template<class T>
    void accumulate(std::span<const T> batch, Backend backend);
    void check_merge(const Tensor& other) const;

    Options options_;
    double tokens_ = 0;
    std::vector<double> sums_, means_, m2_, peaks_;
    std::vector<detail::ExactSum> exact_;
    std::vector<double> low_; // Preallocated scratch for FP32 exact batches.
};

class Collector {
public:
    using Tensors = std::map<std::string, Tensor, std::less<>>;
    Tensor& add_tensor(std::string name, std::size_t channels, Options options = {});
    [[nodiscard]] Tensor& at(std::string_view name);
    [[nodiscard]] const Tensor& at(std::string_view name) const;
    [[nodiscard]] const Tensors& tensors() const noexcept { return tensors_; }
    void merge(const Collector& other);

private:
    Tensors tensors_;
};

[[nodiscard]] Tensor merge(Tensor a, const Tensor& b);
[[nodiscard]] Collector merge(Collector a, const Collector& b);

} // namespace imatrix
