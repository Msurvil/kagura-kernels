#pragma once

#include "rdtscp_prof/clock.hpp"
#include "rdtscp_prof/histogram.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <span>
#include <string_view>

namespace rdtscp_prof {

using BucketId = std::size_t;
inline constexpr BucketId invalid_bucket = static_cast<BucketId>(-1);
inline constexpr std::size_t max_name_length = 63;

struct ReportRow {
    std::string_view bucket_name;
    std::uint64_t count;
    double total_ms;
    double pct_of_parent;
    double mean_us;
    double p50_us;
    double p95_us;
    double p99_us;
    double max_us;
};

namespace detail {

struct Bucket {
    std::array<char, max_name_length + 1> label{};
    BucketId parent = invalid_bucket;
    HdrHistogram ticks;

    [[nodiscard]] std::string_view name() const noexcept { return label.data(); }
};

enum class Format { ascii, csv, json };

BucketId register_bucket(std::span<Bucket> storage, std::size_t& used,
                         std::string_view name, BucketId parent) noexcept;
bool merge_buckets(std::span<Bucket> storage, std::size_t& used,
                   std::span<const Bucket> source) noexcept;
ReportRow make_row(std::span<const Bucket> buckets, BucketId id) noexcept;
void write_report(std::ostream& out, std::span<const Bucket> buckets, Format format);

} // namespace detail

template<std::size_t MaxBuckets>
class CycleProfiler;

class [[nodiscard]] CycleScope {
public:
    template<std::size_t N>
    CycleScope(CycleProfiler<N>& profiler, BucketId id) noexcept
        : target_(profiler.target(id)), native_(profiler.native_),
          start_(target_ ? detail::read_ticks(native_) : 0) {}

    CycleScope(const CycleScope&) = delete;
    CycleScope& operator=(const CycleScope&) = delete;

    ~CycleScope() noexcept {
        if (target_ || boundary_) {
            const auto stop = detail::read_ticks(native_);
            if (target_) {
                target_->record(stop >= start_ ? stop - start_ : 0);
            }
            if (boundary_) {
                *boundary_ = stop;
            }
        }
    }

private:
    template<std::size_t>
    friend class CycleProfiler;

    CycleScope(HdrHistogram* target, bool native, std::uint64_t& boundary) noexcept
        : target_(target), native_(native), start_(boundary), boundary_(&boundary) {}

    HdrHistogram* target_;
    bool native_;
    std::uint64_t start_;
    std::uint64_t* boundary_ = nullptr;
};

// Each instance has one writer. Merge after the workers stop, or synchronize
// just the merge calls externally. No shared registry is touched on a probe.
template<std::size_t MaxBuckets>
class CycleProfiler {
public:
    [[nodiscard]] static CycleProfiler& local() noexcept {
        thread_local CycleProfiler profiler;
        return profiler;
    }

    [[nodiscard]] BucketId add_bucket(std::string_view name,
                                      BucketId parent = invalid_bucket) noexcept {
        return detail::register_bucket(storage_, used_, name, parent);
    }

    [[nodiscard]] std::size_t size() const noexcept { return used_; }

    [[nodiscard]] CycleScope scope(BucketId id) & noexcept {
        return CycleScope(*this, id);
    }

    // Consecutive, non-overlapping scopes share the previous end timestamp.
    // Time between guards belongs to the next interval.
    class Sequence {
    public:
        explicit Sequence(CycleProfiler& profiler) noexcept
            : profiler_(profiler), boundary_(detail::read_ticks(profiler.native_)) {}

        Sequence(const Sequence&) = delete;
        Sequence& operator=(const Sequence&) = delete;

        [[nodiscard]] CycleScope scope(BucketId id) & noexcept {
            return CycleScope(profiler_.target(id), profiler_.native_, boundary_);
        }

    private:
        CycleProfiler& profiler_;
        std::uint64_t boundary_;
    };

    [[nodiscard]] Sequence sequence() & noexcept { return Sequence(*this); }

    bool record_ticks(BucketId id, std::uint64_t ticks) noexcept {
        return id < used_ && storage_[id].ticks.record(ticks);
    }

    [[nodiscard]] const HdrHistogram* histogram(BucketId id) const noexcept {
        return id < used_ ? &storage_[id].ticks : nullptr;
    }

    [[nodiscard]] ReportRow row(BucketId id) const noexcept {
        return detail::make_row(buckets(), id);
    }

    // An empty destination adopts the source layout. A mismatch or count
    // overflow rejects the entire merge before changing any bucket.
    [[nodiscard]] bool merge(const CycleProfiler& other) noexcept {
        return detail::merge_buckets(storage_, used_, other.buckets());
    }

    void reset() noexcept {
        for (std::size_t i = 0; i < used_; ++i) {
            storage_[i].ticks = {};
        }
    }

    void write_ascii(std::ostream& out) const {
        detail::write_report(out, buckets(), detail::Format::ascii);
    }
    void write_csv(std::ostream& out) const {
        detail::write_report(out, buckets(), detail::Format::csv);
    }
    void write_json(std::ostream& out) const {
        detail::write_report(out, buckets(), detail::Format::json);
    }

private:
    friend class CycleScope;

    [[nodiscard]] HdrHistogram* target(BucketId id) noexcept {
        return id < used_ ? &storage_[id].ticks : nullptr;
    }

    [[nodiscard]] std::span<const detail::Bucket> buckets() const noexcept {
        return {storage_.data(), used_};
    }

    std::array<detail::Bucket, MaxBuckets> storage_{};
    std::size_t used_{};
    bool native_ = clock_info().uses_rdtscp;
};

} // namespace rdtscp_prof
