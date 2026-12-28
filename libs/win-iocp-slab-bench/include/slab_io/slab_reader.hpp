// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <system_error>
#include <utility>

namespace slab_io {

inline constexpr std::size_t sector_size = 4096;

inline constexpr std::size_t max_queue_depth = 32;

enum class Backend { automatic, pread, io_uring, mock, iocp };

struct ReaderOptions {
    std::size_t queue_depth = 4;
    std::size_t max_read_size = 8 * 1024 * 1024;
    std::size_t buffer_count = 0;  // 0 uses queue_depth, extra slots allow read-ahead.
    Backend backend = Backend::automatic;
    bool direct_io = true;
    // If set, overrides queue_depth. Both limit concurrent physical reads.
    std::optional<std::size_t> max_qd{};
    std::size_t sub_split = 1;
    // Borrowed, contiguous, already registered by the caller. Keep alive and
    // exclusive until the reader AND all of its completions are destroyed.
    std::span<std::byte> pinned_buffer{};
    bool skip_completion_on_success = true;  // IOCP only, if supported.
};

struct ReadReq {
    std::uint64_t id;
    std::uint64_t offset;
    std::size_t length;
};

struct MockPlan {
    std::uint64_t delay_ticks = 1;
    std::error_code error;
    std::optional<std::size_t> max_bytes{};  // Inject a short physical read.
};

// The source must stay alive and immutable until the reader is destroyed.
struct MockBackend {
    std::span<const std::byte> source;
    // Called once per physical read, with the original logical request.
    using Schedule = MockPlan (*)(const ReadReq&, std::uint64_t sequence) noexcept;
    Schedule schedule = nullptr;
};

namespace detail {
class Pool;
}

// A move-only lease. The byte view is valid until release or destruction.
class Completion {
public:
    Completion(Completion&& other) noexcept;
    Completion& operator=(Completion&& other) noexcept;
    ~Completion();
    void release() noexcept;

    [[nodiscard]] ReadReq request() const noexcept { return request_; }
    [[nodiscard]] std::error_code error() const noexcept { return error_; }
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept { return bytes_; }

private:
    friend class SlabReader;
    Completion(std::shared_ptr<detail::Pool>, std::size_t, ReadReq,
               std::error_code, std::span<const std::byte>) noexcept;
    std::shared_ptr<detail::Pool> pool_;
    std::size_t index_;
    ReadReq request_;
    std::error_code error_;
    std::span<const std::byte> bytes_;
};

// One coordinating thread per reader. Leases may be handed to other threads.
class SlabReader {
public:
    explicit SlabReader(const std::filesystem::path& file, ReaderOptions options = {});
    explicit SlabReader(MockBackend mock, ReaderOptions options = {});
    SlabReader(const SlabReader&) = delete;
    SlabReader& operator=(const SlabReader&) = delete;
    ~SlabReader();

    // Accepts a prefix. Retry the suffix after releasing some completions.
    [[nodiscard]] std::size_t submit_batch(std::span<const ReadReq> requests);
    [[nodiscard]] std::optional<Completion> poll_completed();
    [[nodiscard]] std::optional<Completion> wait_one();
    // Returns the first completion with this id. Preserves other completions.
    [[nodiscard]] std::optional<Completion> wait_one(std::uint64_t id);
    // Non-consuming barrier. Use poll_completed() afterwards to access results.
    void wait_all();

    // Callbacks run on the caller's thread. They can move the lease elsewhere.
    template<class Callback>
    std::size_t poll_completed(Callback&& callback) {
        const auto limit = outstanding();
        std::size_t count = 0;
        while (count < limit) {
            auto item = poll_completed();
            if (!item) break;
            callback(std::move(*item));
            ++count;
        }
        return count;
    }

    template<class Callback>
    void wait_all(Callback&& callback) {
        const auto limit = outstanding();
        for (std::size_t i = 0; i < limit; ++i) {
            auto item = wait_one();
            if (!item) break;
            callback(std::move(*item));
        }
    }

    [[nodiscard]] Backend backend() const noexcept;
    [[nodiscard]] std::size_t alignment() const noexcept;
    [[nodiscard]] std::size_t available() const noexcept;
    [[nodiscard]] std::size_t outstanding() const noexcept;
    [[nodiscard]] std::uint64_t mock_ticks() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::optional<Completion> take(bool wait, std::optional<std::uint64_t> id);
};

} // namespace slab_io
