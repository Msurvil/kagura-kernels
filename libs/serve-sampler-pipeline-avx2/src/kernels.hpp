#pragma once

#include <serve_sampler/sampler.hpp>

#include <algorithm>
#include <limits>

namespace serve_sampler::detail {

inline constexpr float infinity = std::numeric_limits<float>::infinity();

struct Ranked {
    float score;
    TokenId id;
};

inline bool better(Ranked a, Ranked b) noexcept {
    return a.score > b.score || (a.score == b.score && a.id < b.id);
}

// Input arrives in increasing ID order. A later tie can never displace
// the worst retained token. This makes a strict SIMD comparison sufficient.
class TopK {
public:
    TopK(Ranked* entries, std::size_t k, std::size_t vocab) noexcept
        : entries_(entries), limit_(k == 0 ? vocab : std::min(k, vocab)),
          bounded_(limit_ < vocab) {}

    [[nodiscard]] float threshold() const noexcept { return cutoff_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

    void offer(float score, TokenId id) noexcept {
        // Recheck because an earlier lane may already have raised the cutoff.
        if (!(score > cutoff_)) {
            return;
        }
        const Ranked item{score, id};
        if (size_ < limit_) {
            entries_[size_++] = item;
            if (size_ == limit_ && bounded_) {
                std::make_heap(entries_, entries_ + size_, better);
                cutoff_ = entries_[0].score;
            }
            return;
        }

        // Replace the root and restore the worst-first heap in one descent.
        std::size_t hole = 0;
        while (hole < limit_ / 2) {
            std::size_t child = 2 * hole + 1;
            if (child + 1 < limit_ && better(entries_[child], entries_[child + 1])) {
                ++child;
            }
            if (!better(item, entries_[child])) {
                break;
            }
            entries_[hole] = entries_[child];
            hole = child;
        }
        entries_[hole] = item;
        cutoff_ = entries_[0].score;
    }

private:
    Ranked* entries_;
    std::size_t limit_;
    bool bounded_;
    std::size_t size_ = 0;
    float cutoff_ = -infinity;
};

struct Kernels {
    Status (*argmax)(std::span<const float>, Ranked&) noexcept;
    Status (*select)(std::span<const float>, TopK&) noexcept;
    // Scale relative to the maximum, exponentiate, and compact in place.
    std::size_t (*weights)(Ranked*, double*, std::size_t, float, const Parameters&, Math) noexcept;
    void (*normalize)(double*, std::size_t, double) noexcept;
};

extern const Kernels scalar;
#ifdef SAMPLER_HAS_AVX2
extern const Kernels avx2;
#endif

} // namespace serve_sampler::detail
