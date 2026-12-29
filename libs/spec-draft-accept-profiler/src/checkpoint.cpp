#include "spec_draft/report.hpp"
#include "counters.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <utility>

namespace spec_draft {
namespace {

// SDP followed by the format version. Integers are stored least significant byte first.
constexpr std::uint32_t signature = 0x01504453;
static_assert(max_depth <= 255 && max_phases <= 255 && max_tag_bytes <= 255);
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

std::uint32_t checksum(std::span<const std::byte> bytes) noexcept {
    std::uint32_t hash = 2166136261u;
    for (auto b : bytes) hash = (hash ^ std::to_integer<std::uint32_t>(b)) * 16777619u;
    return hash;
}

struct Encoder {
    std::vector<std::byte> bytes;

    void put(std::uint64_t value, unsigned width = 8) {
        for (unsigned i = 0; i < width; ++i) {
            bytes.push_back(static_cast<std::byte>(value & 255u));
            value >>= 8;
        }
    }

    void totals(const Totals& t) {
        put(t.rounds);
        put(t.drafted);
        put(t.accepted);
        put(t.rejections);
        put(t.time.draft_us);
        put(t.time.verify_us);
        put(t.time.io_us);
        put(t.time.rollback_us);
    }
};

struct Decoder {
    std::span<const std::byte> bytes;
    bool failed{};

    std::uint64_t get(unsigned width = 8) noexcept {
        if (bytes.size() < width) {
            failed = true;
            return 0;
        }
        std::uint64_t value = 0;
        for (unsigned i = 0; i < width; ++i) {
            value |= std::to_integer<std::uint64_t>(bytes[i]) << (8 * i);
        }
        bytes = bytes.subspan(width);
        return value;
    }

    std::size_t index() noexcept { return static_cast<std::size_t>(get(1)); }

    Totals totals() noexcept {
        return {get(), get(), get(), get(), {get(), get(), get(), get()}};
    }
};

bool valid_totals(const Totals& t, std::size_t k) noexcept {
    if (!t.rounds) return t == Totals{};
    if (!detail::fits({}, t) || t.rejections > t.rounds || t.accepted > t.drafted ||
        t.rejections > t.drafted - t.accepted) return false;
    // Check upper bounds without overflowing the products.
    const auto bounded = [k](std::uint64_t count, std::uint64_t value) {
        return (k && count > std::numeric_limits<std::uint64_t>::max() / k) || value <= count * k;
    };
    return bounded(t.rounds, t.drafted) && bounded(t.rejections, t.drafted - t.accepted);
}

bool accumulate(Totals& sum, const Totals& t, std::size_t k) noexcept {
    if (!valid_totals(t, k) || !detail::fits(sum, t)) return false;
    detail::add(sum, t);
    return true;
}

bool matches_index(std::uint64_t value, std::uint64_t count, std::size_t index) noexcept {
    return count ? value / count == index && value % count == 0 : value == 0;
}

} // namespace

struct Checkpoint {
    static std::vector<std::byte> save(const RoundProfiler& p) {
        Encoder out;
        out.put(signature, 4);
        out.put(p.config_.baseline_us);
        out.put(p.config_.window_rounds, 2);
        out.put(std::bit_cast<std::uint64_t>(p.config_.drift_threshold));
        out.put(p.largest_k_, 1);
        out.totals(p.totals_);
        for (const auto& t : p.by_depth()) out.totals(t);
        for (const auto& t : p.by_accepted()) out.totals(t);
        out.put(p.phase_count_, 1);
        for (const auto& phase : p.phases()) {
            out.put(phase.tag().size(), 1);
            for (const auto ch : phase.tag()) out.put(static_cast<unsigned char>(ch), 1);
            out.totals(phase.totals);
        }

        out.put(p.drift_.rises);
        out.put(p.drift_.falls);
        out.put(p.drift_.last_change_round);
        const auto capacity = 2 * p.config_.window_rounds;
        const auto n = p.totals_.rounds;
        for (auto i = n - std::min<std::uint64_t>(n, capacity); i < n; ++i) {
            const auto sample = p.ring_[static_cast<std::size_t>(i % capacity)];
            out.put(sample.k, 1);
            out.put(sample.a, 1);
        }
        out.put(checksum(out.bytes), 4);
        return std::move(out.bytes);
    }

    static bool load_groups(Decoder& in, RoundProfiler& p) noexcept {
        const auto k = in.index();
        if (k > max_depth) return false;
        p.largest_k_ = k;
        p.totals_ = in.totals();
        if (!valid_totals(p.totals_, k)) return false;

        Totals depths{}, lengths{}, phases{};
        for (std::size_t i = 0; i <= k; ++i) {
            auto& t = p.depth_[i];
            t = in.totals();
            if (!accumulate(depths, t, i) || !matches_index(t.drafted, t.rounds, i)) return false;
        }
        if (depths != p.totals_ || (k && !p.depth_[k].rounds)) return false;
        for (std::size_t i = 0; i <= k; ++i) {
            auto& t = p.length_[i];
            t = in.totals();
            if (!accumulate(lengths, t, k) || !matches_index(t.accepted, t.rounds, i) ||
                t.rounds - t.rejections != p.depth_[i].rounds - p.depth_[i].rejections) return false;
        }
        if (lengths != p.totals_) return false;
        const auto analysis = p.analyze();
        for (const auto& pos : analysis.positions) {
            if (pos.reached > pos.offered) return false;
        }

        const auto count = in.index();
        if (count > max_phases) return false;
        for (std::size_t i = 0; i < count; ++i) {
            const auto size = in.index();
            if (size > max_tag_bytes || size > in.bytes.size()) return false;
            const std::string_view tag(reinterpret_cast<const char*>(in.bytes.data()), size);
            in.bytes = in.bytes.subspan(size);
            if (!RoundProfiler::valid_tag(tag)) return false;
            for (const auto& phase : p.phases()) {
                if (tag == phase.tag()) return false;
            }
            auto& t = p.add_phase(tag).totals;
            t = in.totals();
            if (!t.rounds || !accumulate(phases, t, k)) return false;
        }
        return !in.failed && phases == p.totals_;
    }

    static bool load_windows(Decoder& in, RoundProfiler& p) noexcept {
        const auto rises = in.get();
        const auto falls = in.get();
        const auto last = in.get();
        const auto capacity = 2 * p.config_.window_rounds;
        const auto n = p.totals_.rounds;
        const auto events = n < capacity ? 0 : n - capacity + 1;
        if (rises > events || falls > events - rises || last > n ||
            ((rises + falls == 0) != (last == 0)) || (last && last < capacity)) return false;

        // Replay at absolute indices so the next eviction matches the original stream.
        std::array<std::uint64_t, max_depth + 1> depths{}, lengths{};
        for (auto i = n - std::min<std::uint64_t>(n, capacity); i < n; ++i) {
            const auto k = in.index();
            const auto a = in.index();
            if (k > p.largest_k_ || a > k ||
                ++depths[k] > p.depth_[k].rounds || ++lengths[a] > p.length_[a].rounds) return false;
            p.slide({static_cast<std::uint16_t>(k), static_cast<std::uint16_t>(a)}, i + 1);
        }
        p.drift_.rises = rises;
        p.drift_.falls = falls;
        p.drift_.last_change_round = last;
        return !in.failed && in.bytes.empty();
    }
};

std::vector<std::byte> serialize(const RoundProfiler& profiler) {
    return Checkpoint::save(profiler);
}

bool restore(std::span<const std::byte> bytes, RoundProfiler& profiler) noexcept {
    if (bytes.size() < 4) return false;
    Decoder in{bytes.first(bytes.size() - 4)};
    if (Decoder{bytes.last(4)}.get(4) != checksum(in.bytes) || in.get(4) != signature) return false;
    const Config config{in.get(), static_cast<std::size_t>(in.get(2)), std::bit_cast<double>(in.get())};
    if (!config.valid()) return false;
    RoundProfiler next(config);
    if (!Checkpoint::load_groups(in, next) || !Checkpoint::load_windows(in, next)) return false;
    profiler = next;
    return true;
}

} // namespace spec_draft
