#include "parity/vectors.hpp"

#include <bit>
#include <cmath>
#include <stdexcept>

namespace parity {
namespace {
class Samples {
public:
    explicit Samples(std::uint64_t seed) : random_(seed) {}
    double uniform() {
        return (static_cast<double>(random_.next() >> 32) + 0.5) * 0x1p-32;
    }
    float normal() {
        if (has_spare_) {
            has_spare_ = false;
            return spare_;
        }
        for (;;) {
            const double a = 2 * uniform() - 1;
            const double b = 2 * uniform() - 1;
            const double r = a * a + b * b;
            if (r >= 1 || r == 0) continue;
            const double scale = std::sqrt(-2 * std::log(r) / r);
            spare_ = static_cast<float>(scale * b);
            has_spare_ = true;
            return static_cast<float>(scale * a);
        }
    }
    float subnormal() {
        const auto u = static_cast<std::uint32_t>(random_.next());
        return std::bit_cast<float>((u & 0x807fffffu) | 1u);
    }
    float sign() { return random_.next() & 1 ? 1.f : -1.f; }
private:
    SplitMix64 random_;
    bool has_spare_{};
    float spare_{};
};
} // namespace

std::string_view name(Pattern p) noexcept {
    switch (p) {
    case Pattern::normal: return "normal";
    case Pattern::outliers: return "outliers";
    case Pattern::subnormal: return "subnormal";
    case Pattern::alternating: return "alternating";
    case Pattern::cancellation: return "cancellation";
    case Pattern::power_law: return "power-law";
    }
    return "unknown";
}

void generate(Pattern p, std::uint64_t seed, std::span<float> w, std::span<float> x) {
    if (x.empty() ? !w.empty() : w.size() % x.size() != 0)
        throw std::invalid_argument("matrix must contain complete rows");
    if (name(p) == "unknown") throw std::invalid_argument("unknown vector pattern");
    Samples s(seed);
    for (std::size_t j = 0; j < x.size(); ++j) {
        switch (p) {
        case Pattern::subnormal: x[j] = s.subnormal(); break;
        case Pattern::alternating: x[j] = std::abs(s.normal()); break;
        case Pattern::cancellation: x[j] = j % 4 ? x[j - j % 4] : s.sign(); break;
        case Pattern::power_law: {
            const auto sign = s.sign();
            x[j] = sign * static_cast<float>(std::pow(static_cast<double>(j + 1), -0.75));
            break;
        }
        default:
            x[j] = s.normal();
            if (p == Pattern::outliers && j % 64 == 0)
                x[j] *= static_cast<float>(16 / std::sqrt(s.uniform()));
        }
    }
    while (!w.empty()) {
        auto row = w.first(x.size());
        for (std::size_t j = 0; j < row.size(); ++j) {
            switch (p) {
            case Pattern::subnormal: row[j] = s.subnormal(); break;
            case Pattern::alternating:
                row[j] = std::copysign(std::abs(s.normal()), j % 2 ? -1.f : 1.f);
                break;
            case Pattern::cancellation:
                if (j % 4 == 0) row[j] = s.sign() * 32768.f;
                else if (j % 4 == 2) row[j] = -row[j - 2];
                else row[j] = s.sign() * 0x1p-12f;
                break;
            default:
                row[j] = s.normal();
                if (p == Pattern::outliers && j % 64 == 0)
                    row[j] *= static_cast<float>(16 / std::sqrt(s.uniform()));
            }
        }
        w = w.subspan(x.size());
    }
}
} // namespace parity
