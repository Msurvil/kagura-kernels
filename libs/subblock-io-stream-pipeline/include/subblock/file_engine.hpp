// SPDX-License-Identifier: MIT
#pragma once

#include "subblock/pipeline.hpp"

#include <filesystem>

namespace subblock {

// Opens one read-only file and owns the worker pool (POSIX) or IOCP (Windows).
class FileEngine final : public ReadEngine {
public:
    explicit FileEngine(const std::filesystem::path& path, std::size_t depth = default_queue_depth);
    ~FileEngine() override;
    std::optional<Completion> submit(ReadOp op) noexcept override;
    Completion wait() noexcept override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace subblock
