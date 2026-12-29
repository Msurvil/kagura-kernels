#pragma once

#include "mxr/format.hpp"

#include <filesystem>
#include <memory>

namespace mxr {

// Positioned transfers must complete the entire span or throw. Keep inputs
// immutable until the operation finishes, including any background reads.
class Source {
public:
    virtual ~Source() = default;
    [[nodiscard]] virtual std::uint64_t size() const = 0;
    virtual void read_at(std::uint64_t offset, Buffer bytes) const = 0;
};

class Sink {
public:
    virtual ~Sink() = default;
    virtual void write_at(std::uint64_t offset, Bytes bytes) = 0;
    virtual void resize(std::uint64_t bytes) = 0;
};

class FileSource final : public Source {
public:
    explicit FileSource(const std::filesystem::path& path);
    ~FileSource() override;
    [[nodiscard]] std::uint64_t size() const override;
    void read_at(std::uint64_t offset, Buffer bytes) const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct Region {
    const Source& source;
    std::uint64_t offset = 0;
};

struct FileRegion {
    std::filesystem::path path;
    std::uint64_t offset = 0;
};

struct RowView {
    Bytes codes;
    Bytes scales;
};

class RowReader {
public:
    explicit RowReader(const Source& source);
    [[nodiscard]] const Header& header() const noexcept { return header_; }
    // One positioned read of the unpadded row. Views borrow the caller's buffer.
    [[nodiscard]] RowView read_row(std::uint64_t index, Buffer buffer) const;
    // Caller-provided scratch must hold at least one stride.
    void verify(Buffer scratch) const;

private:
    const Source& source_;
    Header header_;
};

} // namespace mxr
