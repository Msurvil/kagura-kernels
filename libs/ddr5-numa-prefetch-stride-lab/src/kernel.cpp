#include "loops.hpp"

#include <limits>
#include <stdexcept>

#ifdef DDR5_HAS_AVX2
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace ddr5 {
namespace {

#ifdef DDR5_HAS_AVX2
bool detect_avx2() noexcept {
    constexpr unsigned required = (1u << 27) | (1u << 28); // OSXSAVE and AVX
#ifdef _MSC_VER
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1u << 5)) != 0;
#else
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    unsigned a, b, c, d;
    __cpuid_count(1, 0, a, b, c, d);
    if ((c & required) != required) return false;
    unsigned low, high;
    __asm__("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    if ((low & 6) != 6) return false;
    __cpuid_count(7, 0, a, b, c, d);
    return (b & (1u << 5)) != 0;
#endif
}
#endif

struct Scalar {
    Checksum tail = 0;

    void reduce(const Word* p) noexcept {
        for (std::size_t j = 0; j < words_per_line; ++j) tail += p[j];
    }
    void dot(const Word* a, const Word* b) noexcept {
        for (std::size_t j = 0; j < words_per_line; ++j) tail += Checksum{a[j]} * b[j];
    }
    void strided(const Word* p, std::size_t step) noexcept {
        for (std::size_t j = 0; j < 8; ++j) tail += p[j * step];
    }
    void indirect(const Word* p, const Word* indices) noexcept {
        for (std::size_t j = 0; j < 8; ++j) tail += p[indices[j] * words_per_line];
    }
    Checksum finish() const noexcept { return tail; }
};

} // namespace

bool avx2_available() noexcept {
#ifdef DDR5_HAS_AVX2
    static const bool available = detect_avx2();
    return available;
#else
    return false;
#endif
}

Kernel Kernel::stream(Words data) noexcept {
    return {Operation::stream, data, {}, 0};
}

Kernel Kernel::dot(Words left, Words right) {
    if (left.size() != right.size()) throw std::invalid_argument("unequal dot operands");
    return {Operation::dot, left, right, 0};
}

Kernel Kernel::columns(Words data, std::size_t row_lines) {
    if (row_lines == 0) throw std::invalid_argument("zero column stride");
    return {Operation::columns, data, {}, row_lines};
}

Kernel Kernel::indirect(Words data, Words line_indices) {
    for (auto index : line_indices) {
        if (index >= detail::line_count(data)) throw std::out_of_range("invalid cache line");
    }
    return {Operation::indirect, data, line_indices, 0};
}

std::size_t Kernel::lines_touched() const noexcept {
    if (operation_ == Operation::indirect) return extra_.size();
    return detail::line_count(data_) * (operation_ == Operation::dot ? 2 : 1);
}

Checksum Kernel::reference() const noexcept {
    Checksum sum = 0;
    switch (operation_) {
    case Operation::stream:
        for (auto v : data_) sum += v;
        break;
    case Operation::dot:
        for (std::size_t i = 0; i < data_.size(); ++i) sum += Checksum{data_[i]} * extra_[i];
        break;
    case Operation::columns:
        // Every line contributes once, regardless of the shape of the last row.
        for (std::size_t i = 0; i < data_.size(); i += words_per_line) sum += data_[i];
        break;
    case Operation::indirect:
        for (auto line : extra_) sum += data_[line * words_per_line];
        break;
    }
    return sum;
}

Checksum Kernel::run(Prefetch choice, Backend backend) const noexcept {
    choice = choice.effective();
#ifdef DDR5_HAS_AVX2
    // Gather uses signed 32-bit word offsets. Large streams have no such limit.
    if (backend == Backend::automatic && avx2_available() &&
        (stride_ == 0 || data_.size() <= std::numeric_limits<std::int32_t>::max()))
        return detail::avx2(operation_, data_, extra_, stride_, choice);
#else
    (void)backend;
#endif
    return detail::dispatch<Scalar>(operation_, data_, extra_, stride_, choice);
}

} // namespace ddr5
