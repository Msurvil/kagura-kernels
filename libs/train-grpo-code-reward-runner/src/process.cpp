#include "grpo/process.hpp"

#include <algorithm>
#include <atomic>
#include <exception>
#include <stdexcept>
#include <thread>
#include <utility>

namespace grpo {

ProcessResult ProcessRunner::run(const ProcessSpec& spec) const {
    const auto& path = spec.executable.native();
    if (path.empty() || path.find(std::filesystem::path::value_type{}) != path.npos) {
        throw std::invalid_argument("expected a nonempty executable path without NUL");
    }
    for (const auto& arg : spec.arguments) {
        if (arg.find('\0') != arg.npos) {
            throw std::invalid_argument("process argument contains NUL");
        }
    }
    // Reserve the platform's infinite-wait sentinel.
    if (spec.timeout.count() < 1 || spec.timeout.count() > 0xfffffffeLL) {
        throw std::invalid_argument("timeout must be between 1 and 4294967294 milliseconds");
    }
    return execute(spec);
}

std::vector<ProcessResult> ProcessRunner::run_batch(std::span<const ProcessSpec> specs,
                                                     std::size_t max_workers) const {
    if (max_workers == 0) {
        throw std::invalid_argument("worker count must be positive");
    }
    std::vector<ProcessResult> results(specs.size());
    std::vector<std::exception_ptr> failures(specs.size());
    std::atomic<std::size_t> next{0};
    const auto worker = [&] {
        for (;;) {
            const auto i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= specs.size()) {
                return;
            }
            try {
                results[i] = run(specs[i]);
            } catch (...) {
                failures[i] = std::current_exception();
            }
        }
    };
    {
        const auto count = std::min(specs.size(), max_workers);
        std::vector<std::jthread> pool;
        pool.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            pool.emplace_back(worker);
        }
    } // Join before reading the slots or propagating the first error in input order.
    for (const auto& failure : failures) {
        if (failure) {
            std::rethrow_exception(failure);
        }
    }
    return results;
}

MockProcessRunner::MockProcessRunner(std::map<std::filesystem::path, MockOutcome> outcomes)
    : outcomes_(std::move(outcomes)) {
    for (const auto& entry : outcomes_) {
        if (entry.second.runtime.count() < 0) {
            throw std::invalid_argument("mock runtime must be nonnegative");
        }
    }
}

ProcessResult MockProcessRunner::execute(const ProcessSpec& spec) const {
    const auto it = outcomes_.find(spec.executable);
    if (it == outcomes_.end()) {
        return {ProcessStatus::launch_failed, -1, {},
                std::make_error_code(std::errc::no_such_file_or_directory)};
    }
    const auto& outcome = it->second;
    if (outcome.runtime > spec.timeout) {
        return {ProcessStatus::timed_out, -1, spec.timeout};
    }
    return {ProcessStatus::exited, outcome.exit_code, outcome.runtime};
}

} // namespace grpo
