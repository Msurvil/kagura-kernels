#include "spec_tree_kv/spec_tree_kv.hpp"

#include <bit>
#include <cmath>
#include <limits>

namespace spec_tree_kv {
namespace {

constexpr std::uint32_t high(std::uint64_t value) noexcept {
    return static_cast<std::uint32_t>(value >> 32);
}

double mass(std::span<const double> weights) noexcept {
    double total = 0;
    for (double w : weights) {
        if (!(w >= 0)) {
            return 0;
        }
        total += w;
    }
    return std::isfinite(total) ? total : 0;
}

Token draw(std::span<const double> probabilities, Philox& rng) noexcept {
    double u = rng.uniform();
    Token last_positive = 0;
    for (std::size_t i = 0; i < probabilities.size(); ++i) {
        if (probabilities[i] > 0) {
            last_positive = static_cast<Token>(i);
            if (u < probabilities[i]) {
                return last_positive;
            }
            u -= probabilities[i];
        }
    }
    return last_positive; // Rounding at the upper end of the CDF.
}

} // namespace

std::uint32_t Philox::next() noexcept {
    if (index_ == block_.size()) {
        std::uint32_t a = static_cast<std::uint32_t>(counter_);
        std::uint32_t b = high(counter_);
        std::uint32_t c = static_cast<std::uint32_t>(stream_);
        std::uint32_t d = high(stream_);
        ++counter_;
        auto k0 = static_cast<std::uint32_t>(seed_);
        auto k1 = high(seed_);
        for (int round = 0; round < 10; ++round) {
            const auto ac = 0xd2511f53ULL * a;
            const auto cc = 0xcd9e8d57ULL * c;
            a = high(cc) ^ b ^ k0;
            b = static_cast<std::uint32_t>(cc);
            c = high(ac) ^ d ^ k1;
            d = static_cast<std::uint32_t>(ac);
            k0 += 0x9e3779b9u;
            k1 += 0xbb67ae85u;
        }
        block_ = {a, b, c, d};
        index_ = 0;
    }
    return block_[index_++];
}

double Philox::uniform() noexcept {
    const auto top = static_cast<std::uint64_t>(next() >> 5);
    const auto bottom = next() >> 6;
    return static_cast<double>((top << 26) | bottom) * 0x1.0p-53;
}

Status verify_stochastic(const Tree& tree, std::size_t vocab,
                         std::span<const double> targets,
                         std::span<const double> proposals,
                         std::span<double> scratch, Philox& rng,
                         Verification& result) noexcept {
    if (vocab == 0 || vocab - 1 > std::numeric_limits<Token>::max() ||
        scratch.size() < vocab || targets.size() % vocab != 0 ||
        targets.size() / vocab != tree.size() + 1 || proposals.size() % vocab != 0 ||
        proposals.size() / vocab != tree.size()) {
        return Status::invalid_shape;
    }
    auto residual = scratch.first(vocab);
    auto random = rng;
    Verification path;
    NodeId parent = prefix;
    for (;;) {
        const auto target = targets.subspan(row(parent) * vocab, vocab);
        const double total = mass(target);
        if (total == 0) {
            return Status::invalid_distribution;
        }
        for (std::size_t k = 0; k < vocab; ++k) {
            residual[k] = target[k] / total;
        }

        Mask siblings = tree.children(parent);
        NodeId selected = prefix;
        while (siblings != 0) {
            const auto id = static_cast<NodeId>(std::countr_zero(siblings));
            siblings &= static_cast<Mask>(siblings - 1);
            const Token token = tree.node(id).token;
            const auto q = proposals.subspan(id * vocab, vocab);
            const double q_total = mass(q);
            if (token >= vocab || q_total == 0 || q[token] == 0) {
                return Status::invalid_distribution;
            }
            const double probability = q[token] / q_total;
            if (probability == 0) {
                return Status::invalid_distribution;
            }
            if (residual[token] >= probability ||
                random.uniform() < residual[token] / probability) {
                selected = id;
                break;
            }

            // The accepted mass is min(R,Q). Condition the next attempt on
            // rejection by retaining exactly the positive part of R - Q.
            double remaining = 0;
            for (std::size_t k = 0; k < vocab; ++k) {
                const double diff = residual[k] - q[k] / q_total;
                residual[k] = diff > 0 ? diff : 0;
                remaining += residual[k];
            }
            if (!(remaining > 0)) {
                return Status::invalid_distribution;
            }
            for (double& value : residual) {
                value /= remaining;
            }
        }
        if (selected == prefix) {
            path.next_token = draw(residual, random);
            result = path;
            rng = random;
            return Status::ok;
        }
        path.accepted[path.length++] = selected;
        parent = selected;
    }
}

} // namespace spec_tree_kv
