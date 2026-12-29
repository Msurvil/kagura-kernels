#pragma once

#include "moe/projections.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <vector>

namespace synthetic {

struct Matrices {
    std::vector<float> input, gate, up, down, hidden, output;
};

// Test and benchmark fixture. The deterministic inputs use exactly
// representable binary fractions, independent of library RNG implementations.
class Data {
    std::vector<Matrices> storage_;
    std::uint32_t seed_ = 0x19cfe883u;

    void populate(std::vector<float>& matrix, std::size_t size) {
        matrix.resize(size);
        for (auto& value : matrix) {
            seed_ = seed_ * 1664525u + 1013904223u;
            value = static_cast<float>(static_cast<int>(seed_ >> 16) - 32768) / 262144.0f;
        }
    }

public:
    std::vector<moe::ExpertView> views;

    Data(moe::Shape shape, std::span<const std::uint32_t> widths) : storage_(widths.size()) {
        const std::size_t m = shape.tokens, h = shape.hidden, o = shape.output;
        for (std::size_t e = 0; e < widths.size(); ++e) {
            const auto d = widths[e];
            auto& v = storage_[e];
            populate(v.input, m * d);
            populate(v.gate, h * d);
            populate(v.up, h * d);
            populate(v.down, o * h);
            v.hidden.resize(m * h);
            v.output.resize(m * o);
            views.push_back({d, v.input, v.gate, v.up, v.down, v.hidden, v.output});
        }
    }

    Data(const Data&) = delete;
    Data& operator=(const Data&) = delete;

    void poison() {
        for (auto& v : storage_) {
            for (auto* matrix : {&v.hidden, &v.output}) {
                std::fill(matrix->begin(), matrix->end(), std::numeric_limits<float>::quiet_NaN());
            }
        }
    }

    std::vector<std::uint32_t> bits() const {
        std::vector<std::uint32_t> result;
        for (const auto& v : storage_) {
            for (const auto* matrix : {&v.hidden, &v.output}) {
                for (float x : *matrix) {
                    result.push_back(std::bit_cast<std::uint32_t>(x));
                }
            }
        }
        return result;
    }
};

} // namespace synthetic
