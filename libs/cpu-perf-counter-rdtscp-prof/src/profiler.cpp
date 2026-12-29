#include "rdtscp_prof/profiler.hpp"

#include <algorithm>

namespace rdtscp_prof::detail {

BucketId register_bucket(std::span<Bucket> storage, std::size_t& used,
                         std::string_view name, BucketId parent) noexcept {
    if ((parent != invalid_bucket && parent >= used) || name.empty() ||
        name.size() > max_name_length) {
        return invalid_bucket;
    }
    for (const char c : name) {
        if (c < ' ' || c > '~' || c == '/') {
            return invalid_bucket;
        }
    }
    for (BucketId i = 0; i < used; ++i) {
        if (storage[i].parent == parent && storage[i].name() == name) {
            return i;
        }
    }
    if (used == storage.size()) {
        return invalid_bucket;
    }
    auto& entry = storage[used];
    std::copy(name.begin(), name.end(), entry.label.begin());
    entry.parent = parent;
    return used++;
}

bool merge_buckets(std::span<Bucket> storage, std::size_t& used,
                   std::span<const Bucket> source) noexcept {
    if (used == 0) {
        std::copy(source.begin(), source.end(), storage.begin());
        used = source.size();
        return true;
    }
    if (used != source.size()) {
        return false;
    }
    for (BucketId i = 0; i < used; ++i) {
        const auto& dst = storage[i];
        const auto& src = source[i];
        if (dst.parent != src.parent || dst.name() != src.name() ||
            !dst.ticks.can_merge(src.ticks)) {
            return false;
        }
    }
    for (BucketId i = 0; i < used; ++i) {
        storage[i].ticks.merge(source[i].ticks);
    }
    return true;
}

ReportRow make_row(std::span<const Bucket> buckets, BucketId id) noexcept {
    if (id >= buckets.size()) {
        return {};
    }
    const auto& bucket = buckets[id];
    const auto& hist = bucket.ticks;
    const double us_per_tick = 0.001 / tsc_ghz();
    const double total = hist.total();
    const double parent = bucket.parent == invalid_bucket
        ? total : buckets[bucket.parent].ticks.total();
    return {
        bucket.name(), hist.count(), total * us_per_tick / 1000,
        parent > 0 ? total / parent * 100 : 0,
        hist.count() ? total * us_per_tick / static_cast<double>(hist.count()) : 0,
        static_cast<double>(hist.percentile(50)) * us_per_tick,
        static_cast<double>(hist.percentile(95)) * us_per_tick,
        static_cast<double>(hist.percentile(99)) * us_per_tick,
        static_cast<double>(hist.max()) * us_per_tick
    };
}

} // namespace rdtscp_prof::detail
