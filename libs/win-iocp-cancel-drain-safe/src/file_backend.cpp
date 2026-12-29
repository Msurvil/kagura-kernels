#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

#include "safe_io/file_backend.hpp"

#include <exception>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <type_traits>
#include <vector>

namespace safe_io {
namespace {

#ifdef _WIN32

class FileBackend final : public Backend {
    struct Native {
        OVERLAPPED overlapped{};
        Ticket ticket{};
        std::atomic<bool> published{false};
    };
    static_assert(std::is_standard_layout_v<Native>);

    std::filesystem::path path_;
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE port_ = nullptr;
    std::unique_ptr<Native[]> native_;
    std::thread worker_;
    std::atomic<bool> stopping_{false};

    void start(std::uint32_t capacity) override {
        native_ = std::make_unique<Native[]>(capacity);
        file_ = CreateFileW(path_.c_str(), GENERIC_READ,
                            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                            OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) {
            throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                    "opening input file");
        }
        port_ = CreateIoCompletionPort(file_, nullptr, 0, 1);
        if (!port_) {
            throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                    "creating completion port");
        }
        worker_ = std::thread([this] { pump(); });
    }

    std::uint32_t issue(Request request) noexcept override {
        auto& native = native_[request.ticket.slot];
        native.overlapped = {};
        native.overlapped.Offset = static_cast<DWORD>(request.offset);
        native.overlapped.OffsetHigh = static_cast<DWORD>(request.offset >> 32);
        native.ticket = request.ticket;
        native.published.store(true);
        // Synchronous success also posts a packet. The handle never enables
        // skip-on-success and hEvent remains null.
        if (ReadFile(file_, request.buffer.data(), static_cast<DWORD>(request.buffer.size()),
                     nullptr, &native.overlapped)) {
            return 0;
        }
        const DWORD error = GetLastError();
        if (error == ERROR_IO_PENDING) {
            return 0;
        }
        native.published.store(false);
        if (error == ERROR_HANDLE_EOF) {
            deliver(request.ticket, Outcome::success);
            return 0;
        }
        return error;
    }

    void cancel(std::uint32_t slot) noexcept override {
        // Even ERROR_NOT_FOUND may mean the packet is already queued.
        (void)CancelIoEx(file_, &native_[slot].overlapped);
    }

    void pump() noexcept {
        OVERLAPPED_ENTRY packets[32]{};
        while (!stopping_.load()) {
            ULONG count = 0;
            if (!GetQueuedCompletionStatusEx(port_, packets, 32, &count, 250, FALSE)) {
                if (GetLastError() == WAIT_TIMEOUT) {
                    continue;
                }
                // The sole private port was lost. Recycling would be unsafe.
                std::terminate();
            }
            for (ULONG i = 0; i < count; ++i) {
                auto* ov = packets[i].lpOverlapped;
                if (!ov) {
                    return; // Shutdown marker posted only after the last retirement.
                }
                auto& native = *reinterpret_cast<Native*>(ov);
                if (!native.published.exchange(false)) {
                    std::terminate();
                }
                const auto ticket = native.ticket;
                DWORD bytes = 0;
                // Translate each individual completion, including failed entries
                // in an otherwise successful batch.
                if (GetOverlappedResult(file_, ov, &bytes, FALSE)) {
                    deliver(ticket, Outcome::success, bytes);
                } else {
                    const DWORD error = GetLastError();
                    if (error == ERROR_HANDLE_EOF) {
                        deliver(ticket, Outcome::success);
                    } else {
                        const auto outcome = error == ERROR_OPERATION_ABORTED
                                                 ? Outcome::aborted : Outcome::failed;
                        deliver(ticket, outcome, 0, error);
                    }
                }
            }
        }
    }

    void stop() noexcept override {
        if (worker_.joinable()) {
            stopping_.store(true);
            // A timeout also wakes the pump if posting the marker fails.
            (void)PostQueuedCompletionStatus(port_, 0, 0, nullptr);
            worker_.join();
        }
        if (file_ != INVALID_HANDLE_VALUE) {
            CloseHandle(file_);
        }
        if (port_) {
            CloseHandle(port_);
        }
    }

public:
    FileBackend(const std::filesystem::path& path, std::size_t) : path_(path) {}
};

#else

class FileBackend final : public Backend {
    struct Job {
        Request request{};
        std::atomic<bool> ready{false};
        std::atomic<bool> canceled{false};
    };

    std::filesystem::path path_;
    std::size_t worker_count_;
    int file_ = -1;
    std::uint32_t capacity_ = 0;
    std::unique_ptr<Job[]> jobs_;
    std::vector<std::thread> workers_;
    std::atomic<std::uint64_t> wake_{0};
    std::atomic<bool> stopping_{false};

    void start(std::uint32_t capacity) override {
        static_assert(sizeof(off_t) >= 8);
        capacity_ = capacity;
        jobs_ = std::make_unique<Job[]>(capacity);
        file_ = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
        if (file_ == -1) {
            throw std::system_error(errno, std::generic_category(), "opening input file");
        }
        workers_.reserve(worker_count_);
        for (std::size_t i = 0; i < worker_count_; ++i) {
            workers_.emplace_back([this, i] { pump(i % capacity_); });
        }
    }

    std::uint32_t issue(Request request) noexcept override {
        auto& job = jobs_[request.ticket.slot];
        job.request = request;
        job.canceled.store(false);
        job.ready.store(true);
        wake_.fetch_add(1);
        wake_.notify_one();
        return 0;
    }

    void cancel(std::uint32_t slot) noexcept override {
        jobs_[slot].canceled.store(true);
    }

    void read_job(Job& job) noexcept {
        const auto request = job.request;
        for (;;) {
            if (job.canceled.load()) {
                deliver(request.ticket, Outcome::aborted, 0, ECANCELED);
                return;
            }
            const auto count = ::pread(file_, request.buffer.data(), request.buffer.size(),
                                       static_cast<off_t>(request.offset));
            const int error = errno;
            if (job.canceled.load()) {
                deliver(request.ticket, Outcome::aborted, 0, ECANCELED);
            } else if (count >= 0) {
                deliver(request.ticket, Outcome::success, static_cast<std::size_t>(count));
            } else if (error == EINTR) {
                continue;
            } else {
                deliver(request.ticket, Outcome::failed, 0, static_cast<std::uint32_t>(error));
            }
            return;
        }
    }

    void pump(std::size_t next) noexcept {
        for (;;) {
            // Sample before scanning so an issue between scan and wait wakes us.
            const auto observed = wake_.load();
            if (stopping_.load()) {
                return;
            }
            bool found = false;
            for (std::uint32_t i = 0; i < capacity_; ++i) {
                auto& job = jobs_[next];
                next = (next + 1) % capacity_;
                if (job.ready.load() && job.ready.exchange(false)) {
                    read_job(job);
                    found = true;
                    break;
                }
            }
            if (!found) {
                wake_.wait(observed);
            }
        }
    }

    void stop() noexcept override {
        stopping_.store(true);
        wake_.fetch_add(1);
        wake_.notify_all();
        for (auto& worker : workers_) {
            worker.join();
        }
        if (file_ != -1) {
            ::close(file_);
        }
    }

public:
    FileBackend(const std::filesystem::path& path, std::size_t workers)
        : path_(path), worker_count_(workers) {}
};

#endif

} // namespace

std::unique_ptr<Backend> make_file_backend(const std::filesystem::path& path,
                                           std::size_t workers) {
    if (!workers) {
        throw std::invalid_argument("worker count must be positive");
    }
    return std::make_unique<FileBackend>(path, workers);
}

} // namespace safe_io
