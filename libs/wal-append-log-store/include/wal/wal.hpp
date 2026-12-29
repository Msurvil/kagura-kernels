#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace wal {

struct Options {
    std::uint64_t max_segment_bytes = 64 * 1024 * 1024;
};

enum class ErrorCode {
    Io,
    Locked,
    InvalidArgument,
    RecordTooLarge,
    Exhausted,
    CorruptMidLog
};

class Error : public std::runtime_error {
public:
    Error(ErrorCode code, const std::string& message)
        : std::runtime_error(message), code_(code) {}
    [[nodiscard]] ErrorCode code() const noexcept { return code_; }

private:
    ErrorCode code_;
};

struct Record {
    std::uint64_t lsn;
    std::uint32_t flags;
    std::string payload;  // Arbitrary bytes, including embedded NULs.
};

class Wal;

// A single pass reads one record at a time. Keep the Wal open and defer
// checkpoint deletion until traversal finishes. Appends do not extend the range.
class RecordRange {
    struct Snapshot;
    std::shared_ptr<const Snapshot> snapshot_;
    explicit RecordRange(std::shared_ptr<const Snapshot> snapshot);
    friend class Wal;

public:
    class iterator {
        struct Cursor;
        std::shared_ptr<Cursor> cursor_;
        explicit iterator(std::shared_ptr<const Snapshot> snapshot);
        friend class RecordRange;

    public:
        using value_type = Record;
        using difference_type = std::ptrdiff_t;
        using iterator_concept = std::input_iterator_tag;

        iterator() = default;
        // The reference is valid until the iterator advances.
        const Record& operator*() const;
        const Record* operator->() const { return &**this; }
        iterator& operator++();
        void operator++(int) { ++*this; }
        bool operator==(std::default_sentinel_t) const noexcept;
    };

    [[nodiscard]] iterator begin() const;
    [[nodiscard]] std::default_sentinel_t end() const noexcept { return {}; }
};

// Exclusive directory owner. Serialize all calls. Operations throw wal::Error
// on WAL failures. After a failed write or sync, close and recover before reuse.
class Wal {
public:
    [[nodiscard]] static Wal open_and_recover(const std::filesystem::path& dir,
                                              Options options = {});
    ~Wal();
    Wal(Wal&&) noexcept;
    Wal& operator=(Wal&&) noexcept;

    // Returns the assigned LSN, starting at 1. Call sync() for durability.
    std::uint64_t append(std::string_view payload, std::uint32_t flags = 0);
    void sync();

    [[nodiscard]] RecordRange records(std::uint64_t from_lsn = 1) const;

    template<class Callback>
    void replay(std::uint64_t from_lsn, Callback&& callback) const {
        for (const auto& record : records(from_lsn)) {
            callback(record);
        }
    }

    // Returns the number of whole segments removed. Keeps the last LSN on disk.
    std::size_t truncate_before(std::uint64_t checkpoint_lsn);
    [[nodiscard]] std::uint64_t last_lsn() const noexcept;
    [[nodiscard]] std::uint64_t discarded_tail_bytes() const noexcept;

private:
    struct Impl;
    explicit Wal(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace wal
