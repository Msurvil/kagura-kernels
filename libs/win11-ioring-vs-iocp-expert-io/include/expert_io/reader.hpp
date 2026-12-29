#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>

namespace expert_io {

inline constexpr std::uint32_t sector = 4096;
inline constexpr std::uint32_t max_depth = 32;

enum class Backend { io_ring, iocp, posix };
enum class Status { complete, cancelled, short_read, error };

struct Options {
#ifdef _WIN32
    Backend backend = Backend::io_ring;
#else
    Backend backend = Backend::posix;
#endif
    std::uint32_t queue_depth = 8;
    std::uint32_t split_chunks = 1;
    std::uint32_t max_read_bytes = 10 * 1024 * 1024;
};

struct Request {
    std::uint64_t offset;
    std::uint32_t length;
};

struct Result {
    Status status{};
    // Valid only on complete reads, until the next submit or reader destruction.
    std::span<const std::byte> data{};
    std::uint32_t native_error{}; // errno, Win32 error, or IoRing HRESULT
};

namespace detail { struct State; }

// Single owner thread. At most one batch may be outstanding.
class Reader final {
public:
    explicit Reader(const std::filesystem::path& file, Options options = {});
    ~Reader();
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;

    Backend backend() const noexcept;
    std::string_view backend_name() const noexcept;
    std::uint32_t fallback_error() const noexcept;
    bool busy() const noexcept;

    // Validates the whole batch before starting I/O. Request storage can then be reused.
    void submit(std::span<const Request> batch);
    // Best effort. Completions racing cancellation can succeed. Always follow with wait().
    void cancel() noexcept;
    std::span<const Result> wait();
    // Native I/O call count for the last drained batch. See README for counting rules.
    std::uint64_t io_calls() const noexcept;

private:
    std::unique_ptr<detail::State> state_;
};

} // namespace expert_io
