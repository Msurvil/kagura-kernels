#include <dpo/curriculum.hpp>

#include "detail.hpp"

#include <algorithm>
#include <utility>

namespace dpo {
namespace {

// Partition [0, n) into consecutive slices whose sizes differ by at most one.
std::size_t offset(std::size_t n, std::size_t slices, std::size_t i) noexcept {
    return (n / slices) * i + std::min(i, n % slices);
}

template<class T>
void permute(std::span<T> items, std::uint64_t& state) noexcept {
    for (auto n = items.size(); n > 1; --n) {
        const auto bound = static_cast<std::uint64_t>(n);
        const auto discard = (std::uint64_t{0} - bound) % bound;
        std::uint64_t draw;
        do {
            state += 0x9e3779b97f4a7c15ULL;
            draw = detail::mix(state);
        } while (draw < discard);
        std::swap(items[n - 1], items[static_cast<std::size_t>(draw % bound)]);
    }
}

} // namespace

PromptSplitter::PromptSplitter(SplitConfig config) : config_(config) {
    if (config.validation_bps > 10000 || config.test_bps > 10000 - config.validation_bps) {
        throw std::invalid_argument("Split weights exceed 10000 basis points");
    }
}

Split PromptSplitter::assign(std::uint64_t prompt_id) const noexcept {
    const auto bucket = detail::key(config_.seed, prompt_id) % 10000;
    if (bucket < config_.validation_bps) {
        return Split::Validation;
    }
    return bucket < config_.validation_bps + config_.test_bps ? Split::Test : Split::Train;
}

std::size_t PromptSplitter::select(Split split, std::span<const PreferencePair> input,
                                   std::span<PreferencePair> output) const {
    detail::check_output(input, output);
    if (split != Split::Train && split != Split::Validation && split != Split::Test) {
        throw std::invalid_argument("Unknown split");
    }
    std::size_t kept = 0;
    for (const auto& pair : input) {
        if (assign(pair.prompt_id) == split) {
            output[kept++] = pair;
        }
    }
    return kept;
}

std::size_t EpochBatches::batch_count() const noexcept {
    return indices_.size() / batch_size_ + (indices_.size() % batch_size_ != 0);
}

std::span<const std::size_t> EpochBatches::batch(std::size_t i) const {
    if (i >= batch_count()) {
        throw std::out_of_range("Batch index out of range");
    }
    const auto begin = i * batch_size_;
    return indices_.subspan(begin, std::min(batch_size_, indices_.size() - begin));
}

CurriculumScheduler::CurriculumScheduler(std::size_t capacity, CurriculumConfig config)
    : config_(config) {
    detail::validate(config.rewards);
    if (config.epochs == 0 || config.batch_size == 0) {
        throw std::invalid_argument("Epoch count and batch size must be positive");
    }
    if (config.mode != Curriculum::EasyToHard && config.mode != Curriculum::HardMining &&
        config.mode != Curriculum::BandedInterleaved) {
        throw std::invalid_argument("Unknown curriculum");
    }
    workspace_.resize(capacity);
    plan_.reserve(capacity);
}

void CurriculumScheduler::prepare(std::span<const PreferencePair> pairs) {
    if (pairs.size() > workspace_.size()) {
        throw std::length_error("Scheduler capacity exceeded");
    }
    plan_.clear();
    rank(pairs, 0);
}

void CurriculumScheduler::refresh(std::size_t first_epoch, std::span<const PreferencePair> pairs) {
    if (first_epoch >= config_.epochs) {
        throw std::out_of_range("Epoch index out of range");
    }
    if (pairs.size() != plan_.size()) {
        throw std::invalid_argument("Refresh requires the original number of pairs");
    }
    rank(pairs, offset(plan_.size(), config_.epochs, first_epoch));
}

void CurriculumScheduler::rank(std::span<const PreferencePair> pairs, std::size_t begin) {
    auto ranked = std::span(workspace_).first(pairs.size() - begin);
    for (std::size_t i = 0; i < ranked.size(); ++i) {
        const auto index = begin == 0 ? i : plan_[begin + i];
        ranked[i] = {reward(pairs[index], config_.rewards).adjusted, index};
    }
    const bool hard_first = config_.mode == Curriculum::HardMining;
    std::sort(ranked.begin(), ranked.end(), [hard_first](const Ranked& a, const Ranked& b) {
        if (a.margin == b.margin) {
            return a.index < b.index;
        }
        return hard_first ? a.margin < b.margin : a.margin > b.margin;
    });

    auto state = detail::mix(config_.seed ^ begin);
    plan_.resize(pairs.size());
    if (config_.mode == Curriculum::BandedInterleaved) {
        for (std::size_t band = 0; band < 3; ++band) {
            const auto start = offset(ranked.size(), 3, band);
            const auto end = offset(ranked.size(), 3, band + 1);
            permute(ranked.subspan(start, end - start), state);
        }
        for (std::size_t i = 0; i < ranked.size(); ++i) {
            const auto source = offset(ranked.size(), 3, i % 3) + i / 3;
            plan_[begin + i] = ranked[source].index;
        }
    } else {
        // Break ties before slicing so equal margins do not favor early rows.
        for (std::size_t i = 0; i < ranked.size();) {
            auto end = i + 1;
            while (end < ranked.size() && ranked[i].margin == ranked[end].margin) {
                ++end;
            }
            permute(ranked.subspan(i, end - i), state);
            i = end;
        }
        for (std::size_t i = 0; i < ranked.size(); ++i) {
            plan_[begin + i] = ranked[i].index;
        }
    }
}

std::size_t CurriculumScheduler::epoch_size(std::size_t epoch) const {
    if (epoch >= config_.epochs) {
        throw std::out_of_range("Epoch index out of range");
    }
    return offset(plan_.size(), config_.epochs, epoch + 1) - offset(plan_.size(), config_.epochs, epoch);
}

EpochBatches CurriculumScheduler::epoch(std::size_t epoch, std::span<std::size_t> output) const {
    const auto count = epoch_size(epoch);
    if (output.size() < count) {
        throw std::length_error("Epoch buffer is too short");
    }
    const auto begin = offset(plan_.size(), config_.epochs, epoch);
    auto indices = output.first(count);
    std::copy_n(plan_.begin() + begin, count, indices.begin());
    auto state = detail::key(config_.seed, epoch);
    for (std::size_t i = 0; i < count;) {
        const auto length = std::min(config_.batch_size, count - i);
        permute(indices.subspan(i, length), state);
        i += length;
    }
    return EpochBatches(indices, config_.batch_size);
}

} // namespace dpo
