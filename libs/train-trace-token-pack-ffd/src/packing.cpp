#include "token_pack/packing.hpp"
#include "validation.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>

namespace token_pack {
namespace {

using Index = std::uint32_t;

void check_count(std::uint64_t count) {
    // Leave room for two levels of rounding in the flat segment tree.
    if (count > std::numeric_limits<Index>::max() ||
        count > std::numeric_limits<std::size_t>::max() / 4) {
        throw std::length_error("too many examples or segments");
    }
}

void validate(Options options) {
    detail::check_context(options.max_seq_len);
    if (options.stride > options.max_seq_len ||
        (options.stride != 0 && options.oversize != Oversize::split_stride)) {
        throw std::invalid_argument("stride must fit the context and requires split_stride");
    }
    switch (options.algorithm) {
        case Algorithm::FirstFitDecreasing:
        case Algorithm::BestFitDecreasing:
        case Algorithm::NextFit: break;
        default: throw std::invalid_argument("unknown packing algorithm");
    }
    switch (options.oversize) {
        case Oversize::truncate:
        case Oversize::split_stride:
        case Oversize::drop: break;
        default: throw std::invalid_argument("unknown oversize policy");
    }
}

std::size_t tree_size(std::size_t count) {
    return count == 0 ? 0 : 2 * std::bit_ceil(count);
}

} // namespace

void Packer::reserve(std::size_t max_segments) {
    check_count(max_segments);
    items_.reserve(max_segments);
    bins_.reserve(max_segments);
    segments_.reserve(max_segments);
    tree_.reserve(tree_size(max_segments));
    spare_nodes_.reserve(max_segments);
    // Extracted nodes keep their storage for later ordered-set insertions.
    while (spare_nodes_.size() < max_segments) {
        auto it = by_space_.emplace(0, 0).first;
        spare_nodes_.push_back(by_space_.extract(it));
    }
}

void Packer::pack(std::span<const Example> examples, Options options) {
    plan(examples.size(), [&](std::size_t i) {
        return detail::example_length(examples[i]);
    }, options);
}

void Packer::pack_lengths(std::span<const std::uint32_t> lengths, Options options) {
    plan(lengths.size(), [&](std::size_t i) { return lengths[i]; }, options);
}

template<class LengthAt>
void Packer::plan(std::size_t count, LengthAt length_at, Options options) {
    validate(options);
    check_count(count);
    const auto capacity = options.max_seq_len;
    const auto stride = options.stride == 0 ? capacity : options.stride;
    Statistics totals;
    totals.example_count = static_cast<Index>(count);
    std::uint64_t pieces = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto length = length_at(i);
        if (length == 0) {
            throw std::invalid_argument("empty example");
        }
        totals.input_tokens += length;
        if (length <= capacity) {
            ++pieces;
        } else if (options.oversize == Oversize::drop) {
            ++totals.dropped_examples;
            totals.dropped_tokens += length;
        } else if (options.oversize == Oversize::truncate) {
            ++pieces;
            ++totals.truncated_examples;
            totals.truncated_tokens += length - capacity;
        } else {
            ++totals.split_examples;
            pieces += 1 + (length - 1) / stride;
        }
    }
    check_count(pieces);
    totals.useful_tokens = totals.input_tokens - totals.dropped_tokens - totals.truncated_tokens;

    const auto n = static_cast<std::size_t>(pieces);
    items_.clear();
    items_.reserve(n);
    bins_.reserve(n);
    segments_.reserve(n);
    if (options.algorithm == Algorithm::FirstFitDecreasing) {
        tree_.assign(tree_size(n), 0);
    } else if (options.algorithm == Algorithm::BestFitDecreasing) {
        spare_nodes_.reserve(n);
    }

    for (Index i = 0; i < count; ++i) {
        const auto length = length_at(i);
        if (length <= capacity) {
            items_.push_back({{i, 0, length, length}, 0});
        } else if (options.oversize == Oversize::truncate) {
            items_.push_back({{i, 0, capacity, length}, 0});
        } else if (options.oversize == Oversize::split_stride) {
            Index offset = 0;
            while (offset < length) {
                const auto take = std::min(stride, length - offset);
                items_.push_back({{i, offset, take, length}, 0});
                offset += take;
            }
        }
    }

    if (options.algorithm != Algorithm::NextFit) {
        std::sort(items_.begin(), items_.end(), [](const Item& a, const Item& b) {
            const auto& x = a.segment;
            const auto& y = b.segment;
            if (x.length != y.length) return x.length > y.length;
            if (x.source_index != y.source_index) return x.source_index < y.source_index;
            return x.source_offset < y.source_offset;
        });
    }

    context_ = capacity;
    stats_ = {};
    bins_.clear();
    segments_.clear();
    switch (options.algorithm) {
        case Algorithm::FirstFitDecreasing: first_fit(); break;
        case Algorithm::BestFitDecreasing: best_fit(); break;
        case Algorithm::NextFit: next_fit(); break;
    }
    group_segments();
    totals.total_bin_tokens = static_cast<std::uint64_t>(bins_.size()) * capacity;
    stats_ = totals;
}

void Packer::assign(Item& item, Index bin_index) {
    if (bin_index == bins_.size()) {
        bins_.push_back({0, 0, context_});
    }
    auto& bin = bins_[bin_index];
    bin.remaining -= item.segment.length;
    ++bin.count;
    item.bin = bin_index;
}

void Packer::first_fit() {
    const auto base = tree_.size() / 2;
    for (auto& item : items_) {
        const auto need = item.segment.length;
        auto id = static_cast<Index>(bins_.size());
        // Each subtree stores its largest remaining capacity. Unopened leaves
        // are zero, so the first feasible leaf is always an existing bin.
        if (tree_[1] >= need) {
            std::size_t node = 1;
            while (node < base) {
                node *= 2;
                if (tree_[node] < need) ++node;
            }
            id = static_cast<Index>(node - base);
        }
        assign(item, id);
        std::size_t node = base + id;
        tree_[node] = bins_[id].remaining;
        while (node > 1) {
            node /= 2;
            const auto best = std::max(tree_[2 * node], tree_[2 * node + 1]);
            if (tree_[node] == best) break;
            tree_[node] = best;
        }
    }
}

void Packer::best_fit() {
    // Secondary key breaks equal-space ties by opening order. Only bins
    // with room left need a node, and a placement can reuse the old node.
    try {
        for (auto& item : items_) {
            const auto it = by_space_.lower_bound({item.segment.length, 0});
            auto id = static_cast<Index>(bins_.size());
            if (it != by_space_.end()) {
                id = it->second;
                spare_nodes_.push_back(by_space_.extract(it));
            }
            assign(item, id);
            const auto space = bins_[id].remaining;
            if (space == 0) continue;
            if (spare_nodes_.empty()) {
                by_space_.emplace(space, id);
            } else {
                auto& node = spare_nodes_.back();
                node.value() = {space, id};
                by_space_.insert(std::move(node));
                spare_nodes_.pop_back();
            }
        }
    } catch (...) {
        by_space_.clear();
        bins_.clear();
        throw;
    }
    while (!by_space_.empty()) {
        spare_nodes_.push_back(by_space_.extract(by_space_.begin()));
    }
}

void Packer::next_fit() {
    for (auto& item : items_) {
        auto id = static_cast<Index>(bins_.size());
        if (id != 0 && bins_.back().remaining >= item.segment.length) --id;
        assign(item, id);
    }
}

void Packer::group_segments() {
    // Prefix sums followed by a stable scatter preserve placement order
    // within each bin without per-bin lists or a second sort.
    Index offset = 0;
    for (auto& bin : bins_) {
        bin.first = offset;
        offset += bin.count;
        bin.count = 0;
    }
    segments_.resize(items_.size());
    for (const auto& item : items_) {
        auto& bin = bins_[item.bin];
        segments_[bin.first + bin.count++] = item.segment;
    }
}

std::span<const Segment> Packer::bin(std::size_t index) const {
    const auto& entry = bins_.at(index);
    return std::span<const Segment>(segments_).subspan(entry.first, entry.count);
}

} // namespace token_pack
