#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace wddm {

inline constexpr std::uint64_t MiB = 1024ull * 1024ull;

struct VramBudget {
    std::uint64_t dedicated_budget_bytes{};
    std::uint64_t dedicated_usage_bytes{};
    std::uint64_t shared_spill_bytes{};

    [[nodiscard]] constexpr std::uint64_t free_dedicated_vram() const noexcept {
        return dedicated_budget_bytes > dedicated_usage_bytes
            ? dedicated_budget_bytes - dedicated_usage_bytes : 0;
    }

    // Some counters include bytes already charged beyond the local budget.
    // Treat those and a measured spill as overlapping evidence of paging.
    [[nodiscard]] constexpr std::uint64_t effective_spill_bytes() const noexcept {
        const auto excess = dedicated_usage_bytes > dedicated_budget_bytes
            ? dedicated_usage_bytes - dedicated_budget_bytes : 0;
        return excess > shared_spill_bytes ? excess : shared_spill_bytes;
    }
};

class VramBudgetSource {
public:
    virtual ~VramBudgetSource() = default;
    // On failure leave sample unchanged. Callers must skip the decision.
    [[nodiscard]] virtual bool query(VramBudget& sample) noexcept = 0;
};

struct ReplayFrame {
    std::uint64_t dedicated_budget_bytes{};
    std::uint64_t fixed_usage_bytes{};
    std::uint64_t dwm_bytes{};
};

// The frame storage must outlive the source. The workload can change between
// samples, so two controllers can experience the same external pressure.
class ReplayBudgetSource final : public VramBudgetSource {
public:
    explicit ReplayBudgetSource(std::span<const ReplayFrame> frames) noexcept
        : frames_(frames) {}

    void set_workload_bytes(std::uint64_t bytes) noexcept { workload_ = bytes; }
    void rewind() noexcept { next_ = 0; }
    [[nodiscard]] bool query(VramBudget& sample) noexcept override;

private:
    std::span<const ReplayFrame> frames_;
    std::size_t next_{};
    std::uint64_t workload_{};
};

#ifdef _WIN32
// Pass an application-owned device or counter provider through context.
class Win32BudgetSource final : public VramBudgetSource {
public:
    using Callback = bool (*)(void* context, VramBudget& sample) noexcept;

    Win32BudgetSource(void* context, Callback callback) noexcept
        : context_(context), callback_(callback) {}

    [[nodiscard]] bool query(VramBudget& sample) noexcept override {
        VramBudget next{};
        if (!callback_ || !callback_(context_, next)) {
            return false;
        }
        sample = next;
        return true;
    }

private:
    void* context_;
    Callback callback_;
};
#endif

} // namespace wddm
