#include "internal.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <new>

namespace fpm {
namespace {

static_assert(sizeof(int) == 4);

std::shared_ptr<const int[]> unpack_words(detail::Bytes payload) {
    const auto count = (payload.size() + 3) / 4;
    const auto bytes = count * sizeof(int);
    constexpr auto alignment = std::align_val_t{64};
    std::shared_ptr<int[]> words(static_cast<int*>(::operator new[](bytes, alignment)),
                                 [](int* p) { ::operator delete[](p, alignment); });
    if constexpr (std::endian::native == std::endian::little) {
        words[count - 1] = 0;
        std::memcpy(words.get(), payload.data(), payload.size());
    } else {
        for (std::size_t i = 0; i < count; ++i) {
            std::uint32_t word = 0;
            for (std::size_t j = 0; j < 4 && 4 * i + j < payload.size(); ++j) {
                word |= std::uint32_t{payload[4 * i + j]} << (8 * j);
            }
            words[i] = std::bit_cast<int>(word);
        }
    }
    return words;
}

void check_key(std::uint32_t layer, std::uint32_t expert_id, std::uint32_t layers,
               std::uint32_t experts) {
    if (layer >= layers || expert_id >= experts) {
        throw std::out_of_range("FPM coordinate out of range");
    }
}

} // namespace

Builder::Builder(std::uint32_t layers, std::uint32_t experts, detail::Costs tier_bytes,
                 std::uint64_t layer_budget)
    : layers_(layers), experts_(experts), bits_(detail::bits_for(tier_bytes.size())) {
    const auto size = detail::payload_size(layers, experts, tier_bytes.size());
    costs_.assign(tier_bytes.begin(), tier_bytes.end());
    payload_.resize(size);
    budgets_.assign(layers, layer_budget);
}

Builder& Builder::set(std::uint32_t layer, std::uint32_t expert_id, std::uint32_t tier) {
    check_key(layer, expert_id, layers_, experts_);
    if (tier >= costs_.size() || payload_.empty()) {
        throw std::out_of_range("FPM tier out of range");
    }
    const auto bit = (std::uint64_t{layer} * experts_ + expert_id) * bits_;
    auto& byte = payload_[static_cast<std::size_t>(bit / 8)];
    const auto shift = bit % 8;
    const auto mask = ((1u << bits_) - 1u) << shift;
    byte = static_cast<Tier>((byte & ~mask) | (tier << shift));
    return *this;
}

Builder& Builder::set_layer_budget(std::uint32_t layer, std::uint64_t bytes) {
    if (layer >= budgets_.size()) {
        throw std::out_of_range("FPM layer out of range");
    }
    budgets_[layer] = bytes;
    return *this;
}

FixedPrecisionMap Builder::build() const {
    if (payload_.empty() || costs_.empty() || budgets_.empty()) {
        throw std::logic_error("Cannot build from a moved-from FPM builder");
    }
    return FixedPrecisionMap(layers_, experts_, costs_, payload_, budgets_,
                             detail::fingerprint(layers_, experts_, costs_, payload_));
}

FixedPrecisionMap::FixedPrecisionMap(std::uint32_t layers, std::uint32_t experts,
                                     detail::Costs costs, detail::Bytes payload,
                                     detail::Costs budgets, Fingerprint digest)
    : words_(unpack_words(payload)), layers_(layers), experts_(experts),
      tiers_(static_cast<Tier>(costs.size())), bits_(detail::bits_for(tiers_)),
      word_shift_(bits_ == 2 ? 4 : 3), mask_(static_cast<Tier>((1u << bits_) - 1u)),
      digest_(digest) {
    std::copy(costs.begin(), costs.end(), costs_.begin());
    for (std::uint32_t layer = 0; layer < layers_; ++layer) {
        const auto total = layer_bytes(layer);
        if (!budgets.empty() && total > budgets[layer]) {
            throw std::length_error("FPM layer exceeds its byte budget");
        }
    }
}

std::uint64_t FixedPrecisionMap::layer_bytes(std::uint32_t layer) const {
    if (layer >= layers_) {
        throw std::out_of_range("FPM layer out of range");
    }
    std::uint64_t total = 0;
    for (std::uint32_t id = 0; id < experts_; ++id) {
        const auto tier = lookup(layer, id);
        if (tier >= tiers_) {
            throw std::invalid_argument("FPM payload references an undefined tier");
        }
        if (costs_[tier] > std::numeric_limits<std::uint64_t>::max() - total) {
            throw std::length_error("FPM layer byte count overflows uint64");
        }
        total += costs_[tier];
    }
    return total;
}

Tier FixedPrecisionMap::at(std::uint32_t layer, std::uint32_t expert_id) const {
    check_key(layer, expert_id, layers_, experts_);
    return lookup(layer, expert_id);
}

std::vector<Change> diff(const FixedPrecisionMap& before, const FixedPrecisionMap& after) {
    if (before.num_layers() != after.num_layers() || before.num_experts() != after.num_experts() ||
        !std::ranges::equal(before.tier_bytes(), after.tier_bytes())) {
        throw std::invalid_argument("FPM diff requires matching dimensions and tier definitions");
    }
    std::vector<Change> changes;
    if (before.fingerprint() == after.fingerprint()) {
        return changes;
    }
    for (std::uint32_t layer = 0; layer < before.num_layers(); ++layer) {
        for (std::uint32_t id = 0; id < before.num_experts(); ++id) {
            const auto a = before.lookup(layer, id);
            const auto b = after.lookup(layer, id);
            if (a != b) {
                changes.push_back({{layer, id}, a, b});
            }
        }
    }
    return changes;
}

} // namespace fpm
