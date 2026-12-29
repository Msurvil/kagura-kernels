#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <system_error>
#include <vector>

namespace grpo {

struct ProcessSpec {
    std::filesystem::path executable;
    std::vector<std::string> arguments; // UTF-8, excluding argv[0]
    std::chrono::milliseconds timeout{1000};
};

enum class ProcessStatus { exited, signaled, timed_out, launch_failed, system_error };

struct ProcessResult {
    ProcessStatus status = ProcessStatus::system_error;
    std::int64_t code = -1; // Exit code or signal number, depending on status.
    std::chrono::nanoseconds elapsed{};
    std::error_code error{};

    [[nodiscard]] bool passed() const noexcept {
        return status == ProcessStatus::exited && code == 0;
    }
};

class ProcessRunner {
public:
    virtual ~ProcessRunner() = default;

    [[nodiscard]] ProcessResult run(const ProcessSpec& spec) const;
    [[nodiscard]] std::vector<ProcessResult> run_batch(std::span<const ProcessSpec> specs,
                                                       std::size_t max_workers) const;

private:
    // Implementations must allow concurrent calls for independent tasks.
    virtual ProcessResult execute(const ProcessSpec& spec) const = 0;
};

class LocalProcessRunner final : public ProcessRunner {
private:
    ProcessResult execute(const ProcessSpec& spec) const override;
};

struct MockOutcome {
    std::int64_t exit_code = 0;
    std::chrono::nanoseconds runtime{};
};

class MockProcessRunner final : public ProcessRunner {
public:
    explicit MockProcessRunner(std::map<std::filesystem::path, MockOutcome> outcomes);

private:
    ProcessResult execute(const ProcessSpec& spec) const override;
    std::map<std::filesystem::path, MockOutcome> outcomes_;
};

} // namespace grpo
