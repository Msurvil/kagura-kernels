// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#include "iq1s_moe/moe.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <new>
#include <random>
#include <stdexcept>
#include <type_traits>

std::size_t allocation_count() noexcept;

namespace {
using namespace iq1s_moe;

static_assert(std::is_trivially_copyable_v<ExpertView>);
constexpr std::array paths{SimdPath::Scalar, SimdPath::Avx2Fma, SimdPath::AvxVnni};
constexpr std::size_t max_batch = 8U;
constexpr std::byte guard{0xA5};

void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

void test_validation() {
    constexpr std::size_t h = 512U, i = 768U;
    ExpertWeights weights(h, i);
    const ExpertView view{weights.gate.row_blocks(0), weights.up.row_blocks(0),
                          weights.down.row_blocks(0), h, i};
    check(view.valid() && view.gate_stride == 2U && view.up_stride == 2U &&
          view.down_stride == 3U, "packed strides");
    constexpr auto large = std::numeric_limits<std::size_t>::max();
    const auto bytes = scratch_bytes(h, i, 1U);
    check(bytes > 0U && scratch_bytes(h, i, 0U) == 0U && scratch_bytes(h, i, large) == 0U &&
          scratch_bytes(large - 255U, h, 1U) == 0U, "scratch overflow or zero batch");
    std::vector<std::byte> scratch(bytes, guard);
    std::vector<float> input(h), output(h, -1.0F);
    const auto reject = [&](const ExpertView &bad) {
        check(!bad.valid() && !expert_forward(bad, input, 1U, output, scratch), "invalid view accepted");
    };
    reject({});
    for (auto member : {&ExpertView::gate, &ExpertView::up, &ExpertView::down}) {
        auto bad = view;
        bad.*member = nullptr;
        reject(bad);
        const auto *raw = reinterpret_cast<const std::byte *>(view.gate);
        bad.*member = reinterpret_cast<const IQ1SBlock *>(raw + 1U);
        reject(bad);
    }
    for (auto member : {&ExpertView::hidden_dim, &ExpertView::inter_dim}) {
        for (std::size_t dim : {0U, 255U, 257U}) {
            auto bad = view;
            bad.*member = dim;
            reject(bad);
            check(scratch_bytes(bad.hidden_dim, bad.inter_dim, 1U) == 0U, "invalid scratch shape");
        }
    }
    for (auto member : {&ExpertView::gate_stride, &ExpertView::up_stride, &ExpertView::down_stride}) {
        auto bad = view;
        --(bad.*member);
        reject(bad);
        bad.*member = large;
        reject(bad);
    }
    check(!expert_forward(view, input, 0U, output, scratch), "zero batch");
    check(!expert_forward(view, std::span{input}.first(h - 1U), 1U, output, scratch), "short input");
    check(!expert_forward(view, input, 1U, std::span{output}.first(h - 1U), scratch), "short output");
    check(!expert_forward(view, input, 1U, output, {}), "empty scratch");
    check(!expert_forward(view, input, 1U, output, scratch, static_cast<SimdPath>(99)), "invalid path");
    for (const auto path : paths) {
        check(!expert_forward(view, input, 1U, output, std::span{scratch}.first(bytes - 1U), path),
              "short scratch");
        if (!simd_path_available(path)) {
            check(!expert_forward(view, input, 1U, output, scratch, path), "unavailable path");
        }
    }
    check(std::all_of(output.begin(), output.end(), [](float v) { return v == -1.0F; }) &&
          std::all_of(scratch.begin(), scratch.end(), [](std::byte b) { return b == guard; }),
          "rejected call modified memory");
}

// Populate the compressed representation directly, including both signs and
// varying block scales. No large FP32 weight matrix is needed by the fixture.
void fill(QuantizedMatrix &matrix, std::mt19937 &random) {
    for (std::size_t row = 0; row < matrix.rows(); ++row) {
        for (auto &block : std::span{matrix.row_blocks(row), matrix.blocks_per_row()}) {
            block.d = fp32_to_fp16(0.001F * static_cast<float>(1U + random() % 5U));
            for (auto &low : block.qs) low = static_cast<std::uint8_t>(random());
            for (auto &high : block.qh) high = static_cast<std::uint16_t>(random());
        }
    }
}

std::vector<IQ1SBlock> padded(const QuantizedMatrix &matrix, std::size_t stride) {
    const auto width = matrix.blocks_per_row();
    std::vector<IQ1SBlock> blocks((matrix.rows() - 1U) * stride + width);
    for (std::size_t row = 0; row < matrix.rows(); ++row) {
        std::copy_n(matrix.row_blocks(row), width, blocks.data() + row * stride);
    }
    return blocks;
}

double min_cosine = 1.0;
void compare(std::span<const float> reference, std::span<const float> output,
             std::size_t h, SimdPath path) {
    for (std::size_t first = 0; first < output.size(); first += h) {
        double xx = 0.0, yy = 0.0, xy = 0.0, error = 0.0;
        for (std::size_t j = first; j < first + h; ++j) {
            const double x = reference[j], y = output[j];
            xx += x * x;
            yy += y * y;
            xy += x * y;
            error += (x - y) * (x - y);
        }
        const double cosine = xy / std::sqrt(xx * yy);
        const double tolerance = path == SimdPath::AvxVnni ? 0.032 : 0.0001;
        check(cosine >= 0.9995 && error <= tolerance * tolerance * xx, "token cosine or relative L2 error");
        check(path != SimdPath::Scalar || error == 0.0, "scalar differs from routed reference");
        min_cosine = std::min(min_cosine, cosine);
    }
}

void test_shape(std::size_t h, std::size_t i, bool use_padding) {
    std::mt19937 random(42U);
    MoeModel model(h, i, 1U);
    auto &w = model.expert(0);
    fill(w.gate, random);
    fill(w.up, random);
    fill(w.down, random);
    ExpertView view{w.gate.row_blocks(0), w.up.row_blocks(0), w.down.row_blocks(0), h, i};
    std::vector<IQ1SBlock> gate, up, down;
    if (use_padding) {
        view.gate_stride += 1U;
        view.up_stride += 3U;
        view.down_stride += 2U;
        gate = padded(w.gate, view.gate_stride);
        up = padded(w.up, view.up_stride);
        down = padded(w.down, view.down_stride);
        view.gate = gate.data();
        view.up = up.data();
        view.down = down.data();
    }
    check(view.valid(), "valid shape rejected");
    std::vector<float> input(h * max_batch), reference(input.size()), actual(input.size());
    for (auto &v : input) v = static_cast<float>(random() % 10001U) / 5000.0F - 1.0F;
    std::array<Route, max_batch> routes{};
    for (auto &route : routes) {
        route.count = 1U;
        route.weight[0] = 1.0F;
    }
    MoeWorkspace workspace(max_batch, h, i, 1U);
    check(reference_moe_forward(model, input, max_batch, routes, reference, workspace), "reference");

    // Deliberately offset the scratch pointer and guard the exact requested extent.
    std::vector<std::byte> storage(scratch_bytes(h, i, max_batch) + 2U, guard);
    for (const std::size_t m : {1U, 2U, 4U, 5U, 8U}) {
        const auto in = std::span{input}.first(m * h);
        const auto out = std::span{actual}.first(m * h);
        const auto scratch = std::span{storage}.subspan(1U, scratch_bytes(h, i, m));
        for (auto path : paths) {
            if (!simd_path_available(path)) continue;
            std::fill(out.begin(), out.end(), std::numeric_limits<float>::quiet_NaN());
            const auto before = allocation_count();
            const bool ok = expert_forward(view, in, m, out, scratch, path);
            check(allocation_count() == before, "heap allocation in forward");
            check(ok, "expert forward");
            check(storage.front() == guard && storage[scratch.size() + 1U] == guard, "scratch overrun");
            compare(reference, out, h, path);
        }
    }
    if (use_padding) {
        // A pre-existing view must observe replacement blocks in the same storage.
        std::fill(down.begin(), down.end(), IQ1SBlock{});
        const auto before = allocation_count();
        const bool ok = expert_forward(view, input, max_batch, actual, storage);
        check(allocation_count() == before && ok, "auto dispatch or allocation");
        check(std::all_of(actual.begin(), actual.end(), [](float v) { return v == 0.0F; }),
              "view did not observe the caller's update");
    }
}
} // namespace

int main() {
    try {
        check(simd_path_available(SimdPath::Scalar) &&
              simd_path_available(SimdPath::Avx2Fma) == cpu_has_avx2_fma() &&
              simd_path_available(SimdPath::AvxVnni) == (selected_simd_path() == SimdPath::AvxVnni),
              "path availability");
        const auto before = allocation_count();
        ::operator delete(::operator new(1U));
        ::operator delete[](::operator new[](32U, std::align_val_t{32}), std::align_val_t{32});
        check(allocation_count() == before + 2U, "allocation counter inactive");
        test_validation();
        test_shape(256U, 256U, false);
        test_shape(256U, 512U, true);
        test_shape(512U, 256U, true);
        test_shape(2048U, 1024U, false);
        test_shape(5120U, 2304U, false);
        std::cout.precision(12);
        std::cout << "ExpertView paths: Scalar"
                  << (simd_path_available(SimdPath::Avx2Fma) ? " AVX2+FMA" : "")
                  << (simd_path_available(SimdPath::AvxVnni) ? " AVX-VNNI" : "")
                  << ", minimum per-token cosine=" << min_cosine << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "ExpertView test failure: " << error.what() << '\n';
        return 1;
    }
}
