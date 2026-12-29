#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <span>

namespace mxfp4 {

using Bytes = std::span<const std::uint8_t>;
using MutableBytes = std::span<std::uint8_t>;

// Each operation transfers the complete span or throws.
class Reader {
public:
    virtual ~Reader() = default;
    virtual std::uint64_t size() const noexcept = 0;
    virtual void read(std::uint64_t offset, MutableBytes destination) = 0;
};

class Writer {
public:
    virtual ~Writer() = default;
    virtual void write(Bytes source) = 0;
};

class MemoryReader final : public Reader {
public:
    explicit MemoryReader(Bytes bytes) : bytes_(bytes) {}
    std::uint64_t size() const noexcept override { return bytes_.size(); }
    void read(std::uint64_t offset, MutableBytes destination) override;

private:
    Bytes bytes_;
};

class MemoryWriter final : public Writer {
public:
    explicit MemoryWriter(MutableBytes buffer) : buffer_(buffer) {}
    void write(Bytes source) override;
    std::size_t written() const noexcept { return position_; }

private:
    MutableBytes buffer_;
    std::size_t position_ = 0;
};

class FileReader final : public Reader {
public:
    explicit FileReader(const std::filesystem::path& path);
    std::uint64_t size() const noexcept override { return length_; }
    void read(std::uint64_t offset, MutableBytes destination) override;

private:
    std::ifstream file_;
    std::uint64_t length_;
};

class FileWriter final : public Writer {
public:
    // Creates a new file exclusively. Call close() to report flush failures.
    explicit FileWriter(const std::filesystem::path& path);
    ~FileWriter() override;
    FileWriter(const FileWriter&) = delete;
    FileWriter& operator=(const FileWriter&) = delete;
    void write(Bytes source) override;
    void close();

private:
    std::FILE* file_ = nullptr;
    std::array<char, 16384> buffer_;
};

} // namespace mxfp4
