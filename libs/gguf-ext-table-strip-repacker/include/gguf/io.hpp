#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <span>
#include <stdexcept>

namespace gguf {

struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// All transfers must complete in full or throw. The input stays stable during a pass.
struct Input {
    virtual ~Input() = default;
    virtual std::uint64_t size() const = 0;
    virtual void read_at(std::uint64_t offset, std::span<std::byte> dst) const = 0;
};

struct Output {
    virtual ~Output() = default;
    virtual void write(std::span<const std::byte> src) = 0;
};

class FileInput final : public Input {
public:
    explicit FileInput(const std::filesystem::path& path);
    ~FileInput() override;
    FileInput(const FileInput&) = delete;
    FileInput& operator=(const FileInput&) = delete;
    std::uint64_t size() const override { return size_; }
    void read_at(std::uint64_t offset, std::span<std::byte> dst) const override;

private:
    std::uint64_t size_;
    std::FILE* file_;
    mutable std::uint64_t position_ = 0;
};

// Creates a new path exclusively. Uncommitted files are removed on destruction.
class FileOutput final : public Output {
public:
    explicit FileOutput(const std::filesystem::path& path);
    ~FileOutput() override;
    FileOutput(const FileOutput&) = delete;
    FileOutput& operator=(const FileOutput&) = delete;
    void write(std::span<const std::byte> src) override;
    void close();
    void commit();

private:
    std::filesystem::path path_;
    std::FILE* file_;
    bool committed_ = false;
    bool failed_ = false;
};

} // namespace gguf
