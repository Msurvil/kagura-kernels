#pragma once

#include <dpo/reward.hpp>

#include <vector>

namespace dpo {

enum class Split { Train, Validation, Test };

struct SplitConfig {
    std::uint64_t seed{};
    std::uint32_t validation_bps{1000};
    std::uint32_t test_bps{1000};
};

class PromptSplitter {
public:
    explicit PromptSplitter(SplitConfig config = {});
    [[nodiscard]] Split assign(std::uint64_t prompt_id) const noexcept;
    [[nodiscard]] std::size_t select(Split split, std::span<const PreferencePair> input,
                                     std::span<PreferencePair> output) const;

private:
    SplitConfig config_;
};

enum class Curriculum { EasyToHard, HardMining, BandedInterleaved };

struct CurriculumConfig {
    Curriculum mode{Curriculum::EasyToHard};
    std::size_t epochs{1};
    std::size_t batch_size{32};
    std::uint64_t seed{};
    RewardConfig rewards{};
};

// A view into the caller's epoch buffer. Indices refer to the input of prepare().
class EpochBatches {
public:
    [[nodiscard]] std::span<const std::size_t> indices() const noexcept { return indices_; }
    [[nodiscard]] std::size_t batch_count() const noexcept;
    [[nodiscard]] std::span<const std::size_t> batch(std::size_t i) const;

private:
    friend class CurriculumScheduler;
    EpochBatches(std::span<const std::size_t> indices, std::size_t batch_size)
        : indices_(indices), batch_size_(batch_size) {}

    std::span<const std::size_t> indices_;
    std::size_t batch_size_;
};

class CurriculumScheduler {
public:
    explicit CurriculumScheduler(std::size_t capacity, CurriculumConfig config = {});
    CurriculumScheduler(CurriculumScheduler&&) noexcept = default;
    CurriculumScheduler& operator=(CurriculumScheduler&&) noexcept = default;

    void prepare(std::span<const PreferencePair> pairs);
    // Supply the same rows in the same positions, with updated model values.
    // Earlier epochs stay fixed. Only unseen indices participate in reranking.
    void refresh(std::size_t first_epoch, std::span<const PreferencePair> pairs);
    [[nodiscard]] std::size_t epoch_size(std::size_t epoch) const;
    [[nodiscard]] EpochBatches epoch(std::size_t epoch, std::span<std::size_t> output) const;

private:
    struct Ranked {
        double margin;
        std::size_t index;
    };

    void rank(std::span<const PreferencePair> pairs, std::size_t begin);

    CurriculumConfig config_;
    std::vector<Ranked> workspace_;
    std::vector<std::size_t> plan_;
};

} // namespace dpo
