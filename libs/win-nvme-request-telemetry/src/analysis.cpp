#include "nvme_telemetry/analysis.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nvme_telemetry {
namespace {

constexpr auto limit = (std::numeric_limits<std::uint64_t>::max)();

std::uint64_t rank_of(std::uint64_t count, unsigned per_mille) noexcept {
    return (count / 1000) * per_mille + ((count % 1000) * per_mille + 999) / 1000;
}

std::size_t bucket_of(std::uint64_t value) noexcept {
    if (value < 256) {
        return static_cast<std::size_t>(value);
    }
    const auto shift = static_cast<unsigned>(std::bit_width(value)) - 8;
    return shift * 128 + static_cast<std::size_t>(value >> shift);
}

std::uint64_t bucket_upper(std::size_t index) noexcept {
    if (index < 256) {
        return index;
    }
    const auto shift = index / 128 - 1;
    const std::uint64_t prefix = 128 + index % 128;
    return (prefix << shift) | ((std::uint64_t{1} << shift) - 1);
}

LatencyStats exact_stats(std::vector<std::uint64_t>& samples, const detail::DurationSum& sum) {
    std::sort(samples.begin(), samples.end());
    const auto pick = [&](unsigned p) {
        return samples[static_cast<std::size_t>(rank_of(samples.size(), p) - 1)];
    };
    return {pick(500), pick(900), pick(990), pick(999),
            sum.value() / static_cast<double>(samples.size())};
}

} // namespace

void detail::DurationSum::add(std::uint64_t ns) noexcept {
    low += ns;
    high += low < ns;
}

double detail::DurationSum::value() const noexcept {
    return static_cast<double>(high) * 0x1p64 + static_cast<double>(low);
}

void LatencyHistogram::add(std::uint64_t ns) noexcept {
    if (count_ == limit) return;
    ++buckets_[bucket_of(ns)];
    ++count_;
    maximum_ = (std::max)(maximum_, ns);
    sum_.add(ns);
}

std::uint64_t LatencyHistogram::percentile(unsigned per_mille) const {
    if (per_mille == 0 || per_mille > 1000) {
        throw std::out_of_range("percentile must be in [1, 1000] per mille");
    }
    if (count_ == 0) return 0;
    auto rank = rank_of(count_, per_mille);
    for (std::size_t i = 0; i < buckets_.size(); ++i) {
        if (buckets_[i] >= rank) {
            return (std::min)(bucket_upper(i), maximum_);
        }
        rank -= buckets_[i];
    }
    return maximum_;
}

LatencyStats LatencyHistogram::stats() const {
    if (count_ == 0) return {};
    return {percentile(500), percentile(900), percentile(990), percentile(999),
            sum_.value() / static_cast<double>(count_)};
}

Summary analyze(std::span<const IoRequestRecord> records) {
    Summary result;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> intervals;
    std::array<std::vector<std::uint64_t>, stage_names.size()> samples;
    std::array<detail::DurationSum, stage_names.size()> sums{};
    intervals.reserve(records.size());
    for (auto& series : samples) series.reserve(records.size());

    for (const auto& record : records) {
        const auto deltas = stage_deltas(record);
        if (!deltas) {
            ++result.excluded;
            continue;
        }
        if (record.bytes > limit - result.total_bytes) {
            throw std::overflow_error("total byte count exceeds 64 bits");
        }
        ++result.accepted;
        result.total_bytes += record.bytes;
        intervals.emplace_back(record.enqueue_ns, record.h2d_ready_ns);
        for (std::size_t i = 0; i < samples.size(); ++i) {
            samples[i].push_back((*deltas)[i]);
            sums[i].add((*deltas)[i]);
        }
    }
    if (intervals.empty()) return result;

    for (std::size_t i = 0; i < samples.size(); ++i) {
        result.stages[i] = exact_stats(samples[i], sums[i]);
    }

    std::sort(intervals.begin(), intervals.end());
    const auto first = intervals.front().first;
    auto frontier = first;
    for (const auto& [start, end] : intervals) {
        if (end > frontier) {
            result.busy_ns += end - (std::max)(frontier, start);
            frontier = end;
        }
    }
    result.span_ns = frontier - first;
    if (result.span_ns != 0) {
        result.effective_gbps = static_cast<double>(result.total_bytes) /
                                static_cast<double>(result.span_ns);
    }
    if (result.busy_ns != 0) {
        // Subtract in integer space so even a 1 ns overlap remains visible.
        auto hidden = sums.back();
        hidden.high -= hidden.low < result.busy_ns;
        hidden.low -= result.busy_ns;
        result.overlap_efficiency = hidden.value() / sums.back().value();
    }
    return result;
}

} // namespace nvme_telemetry
