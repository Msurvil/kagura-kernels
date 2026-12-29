#pragma once

#include "ngram/layout.hpp"

#include <filesystem>
#include <span>

namespace ngram {

class BlockFile {
public:
    virtual ~BlockFile() = default;
    virtual std::uint64_t size_bytes() const noexcept = 0;

    // Enforce the same sector contract for every backend.
    void read(std::uint64_t offset, std::span<Byte> destination) const;

private:
    virtual void read_blocks(std::uint64_t offset, std::span<Byte> destination) const = 0;
};

class MemoryBlockFile final : public BlockFile {
public:
    explicit MemoryBlockFile(std::span<const Byte> data) : data_(data) {}
    std::uint64_t size_bytes() const noexcept override { return data_.size(); }

private:
    void read_blocks(std::uint64_t offset, std::span<Byte> destination) const override;
    std::span<const Byte> data_;
};

enum class IoMode { buffered, direct };

class DiskBlockFile final : public BlockFile {
public:
    explicit DiskBlockFile(const std::filesystem::path& path, IoMode mode = IoMode::buffered);
    ~DiskBlockFile() override;
    DiskBlockFile(const DiskBlockFile&) = delete;
    DiskBlockFile& operator=(const DiskBlockFile&) = delete;

    std::uint64_t size_bytes() const noexcept override { return size_; }

private:
    void read_blocks(std::uint64_t offset, std::span<Byte> destination) const override;
#ifdef _WIN32
    void* handle_;
#else
    int handle_;
#endif
    std::uint64_t size_;
};

} // namespace ngram
