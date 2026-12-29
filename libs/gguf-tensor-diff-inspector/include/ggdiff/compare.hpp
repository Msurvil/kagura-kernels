#pragma once

#include "archive.hpp"

#include <array>
#include <optional>
#include <string_view>

namespace ggdiff {

struct Sampling {
    std::uint64_t max_samples = 4096;
    std::uint64_t seed = 0;
};

struct Metrics {
    std::uint64_t samples = 0;
    std::uint64_t bytes_read = 0;
    std::uint64_t non_finite = 0;
    double rmse = 0;
    double max_abs_err = 0;
    double cosine = 1;
    double sqnr_db = 0;
};

// Both tensors must have the same shape. No allocation on the successful path.
Metrics compare_tensor(Archive& a, const Tensor& ta, Archive& b, const Tensor& tb,
                       Sampling sampling = {});

enum class Status { Matched, OnlyInA, OnlyInB, ShapeMismatch, DtypeChanged };
std::string_view status_name(Status status) noexcept;

struct Thresholds {
    std::optional<double> max_rmse;
    std::optional<double> max_abs_err;
    std::optional<double> min_cosine;
    std::optional<double> min_sqnr_db;
    bool strict_topology = false;
};

struct Options {
    Sampling sampling;
    Thresholds thresholds;
};

struct Difference {
    std::optional<Tensor> a;
    std::optional<Tensor> b;
    Status status;
    std::optional<Metrics> metrics;
    std::string failure;
    const std::string& name() const { return a ? a->name : b->name; }
};

struct Report {
    Format format_a;
    Format format_b;
    Options options;
    std::vector<Difference> tensors;
    std::array<std::size_t, 5> counts{};
    std::vector<std::size_t> top;  // Indices into tensors, highest drift first.
    std::size_t failures = 0;
    bool passed() const noexcept { return failures == 0; }
};

Report compare(Archive& a, Archive& b, Options options = {});

} // namespace ggdiff
