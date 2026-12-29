#pragma once

#include "tk64/top64.hpp"

#include <filesystem>
#include <iosfwd>
#include <memory>
#include <stdexcept>

namespace tk64 {

class ArchiveError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class Top64Writer {
public:
    explicit Top64Writer(const std::filesystem::path& file);
    explicit Top64Writer(std::ostream& output);
    ~Top64Writer();
    Top64Writer(const Top64Writer&) = delete;
    Top64Writer& operator=(const Top64Writer&) = delete;

    void append(const Top64& sample);
    [[nodiscard]] std::size_t size() const noexcept;
    // Flush the final chunk and directory. Call explicitly to observe I/O errors.
    void finish();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Borrows a single compressed record. The backing bytes must remain available.
class Top64View {
public:
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept { return bytes_; }
    [[nodiscard]] double logsumexp() const noexcept;
    [[nodiscard]] double p_tail() const noexcept;
    [[nodiscard]] Top64 decode() const;

private:
    friend class Top64Reader;
    explicit Top64View(std::span<const std::byte> bytes) : bytes_(bytes) {}
    std::span<const std::byte> bytes_;
};

class Top64Reader {
public:
    explicit Top64Reader(const std::filesystem::path& file);
    // The caller keeps the buffer alive and immutable for the reader's lifetime.
    explicit Top64Reader(std::span<const std::byte> archive);
    ~Top64Reader();
    Top64Reader(const Top64Reader&) = delete;
    Top64Reader& operator=(const Top64Reader&) = delete;

    [[nodiscard]] std::size_t size() const noexcept { return count_; }
    [[nodiscard]] Top64View at(std::size_t index) const;
    [[nodiscard]] Top64 read(std::size_t index) const { return at(index).decode(); }
    bool next(Top64& sample);
    void rewind() noexcept { cursor_ = 0; }

private:
    struct Mapping;
    std::unique_ptr<Mapping> mapping_;
    std::span<const std::byte> bytes_;
    std::size_t count_{}, directory_{}, cursor_{};
    void validate();
};

} // namespace tk64
