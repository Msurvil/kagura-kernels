#include "io.hpp"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <system_error>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace kv::detail {
namespace {
namespace fs = std::filesystem;
constexpr std::size_t batch_pages = 256;
constexpr std::size_t batch_bytes = batch_pages * page_size;

#ifdef _WIN32
using Handle = HANDLE;
const Handle invalid = INVALID_HANDLE_VALUE;
[[noreturn]] void fail(const char* operation, DWORD code = GetLastError()) {
    throw std::system_error(static_cast<int>(code), std::system_category(), operation);
}
#else
using Handle = int;
constexpr Handle invalid = -1;
[[noreturn]] void fail(const char* operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}
#endif

struct File {
    Handle h = invalid;
    File() = default;
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    ~File() { close(); }

    void close() noexcept {
        if (h == invalid) return;
#ifdef _WIN32
        CloseHandle(h);
#else
        ::close(h);
#endif
        h = invalid;
    }

    void open(const fs::path& path, bool data, bool direct, bool fresh = false) {
#ifdef _WIN32
        DWORD flags = FILE_ATTRIBUTE_NORMAL;
        if (data) flags |= FILE_FLAG_OVERLAPPED;
        if (direct) flags |= FILE_FLAG_NO_BUFFERING;
        h = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                        fresh ? CREATE_NEW : OPEN_ALWAYS, flags, nullptr);
        if (h == invalid) fail("CreateFile");
#else
        int flags = O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW;
        if (fresh) flags |= O_EXCL;
        if (direct) flags |= O_DIRECT;
        h = ::open(path.c_str(), flags, 0600);
        if (h == invalid) fail("open");
        if (data && flock(h, LOCK_EX | LOCK_NB) != 0) fail("lock data file");
#endif
    }

    std::uint64_t size() const {
#ifdef _WIN32
        LARGE_INTEGER length;
        if (!GetFileSizeEx(h, &length)) fail("GetFileSizeEx");
        return static_cast<std::uint64_t>(length.QuadPart);
#else
        struct stat info{};
        if (fstat(h, &info)) fail("fstat");
        return static_cast<std::uint64_t>(info.st_size);
#endif
    }

    void sync() const {
#ifdef _WIN32
        if (!FlushFileBuffers(h)) fail("FlushFileBuffers");
#else
        while (fsync(h)) {
            if (errno != EINTR) fail("fsync");
        }
#endif
    }

    void resize(std::uint64_t length) const {
#ifdef _WIN32
        LARGE_INTEGER position;
        position.QuadPart = static_cast<LONGLONG>(length);
        if (!SetFilePointerEx(h, position, nullptr, FILE_BEGIN) || !SetEndOfFile(h))
            fail("truncate");
#else
        if (ftruncate(h, static_cast<off_t>(length))) fail("ftruncate");
#endif
        sync();
    }

    // Windows uses this synchronous path only for the WAL.
    void exact(bool writing, std::uint64_t offset, std::byte* bytes, std::size_t count) const {
#ifdef _WIN32
        LARGE_INTEGER position;
        position.QuadPart = static_cast<LONGLONG>(offset);
        if (!SetFilePointerEx(h, position, nullptr, FILE_BEGIN)) fail("seek WAL");
#endif
        while (count > 0) {
            const auto amount = std::min(count, batch_bytes);
#ifdef _WIN32
            DWORD done{};
            const auto requested = static_cast<DWORD>(amount);
            const BOOL ok = writing ? WriteFile(h, bytes, requested, &done, nullptr)
                                    : ReadFile(h, bytes, requested, &done, nullptr);
            if (!ok) fail("WAL I/O");
#else
            const auto at = static_cast<off_t>(offset);
            const auto done = writing ? pwrite(h, bytes, amount, at) : pread(h, bytes, amount, at);
            if (done < 0) {
                if (errno == EINTR) continue;
                fail(writing ? "pwrite" : "pread");
            }
            offset += static_cast<std::uint64_t>(done);
#endif
            if (done == 0) throw Corruption("unexpected end of file or short write");
            count -= static_cast<std::size_t>(done);
            bytes += done;
        }
    }

    void write_wal(std::uint64_t offset, std::span<const std::byte> record) const {
        exact(true, offset, const_cast<std::byte*>(record.data()), record.size());
        sync();
    }
};

#ifndef _WIN32
void sync_directory(const fs::path& path) {
    File directory;
    directory.h = ::open(path.c_str(), O_DIRECTORY | O_CLOEXEC | O_RDONLY);
    if (directory.h == invalid) fail("open directory");
    directory.sync();
}
#endif

struct Buffer {
    alignas(page_size) std::array<std::byte, batch_bytes> bytes;
    std::span<const Transfer> batch;
    std::exception_ptr error;
#ifdef _WIN32
    OVERLAPPED request{};
    bool pending = false;
    DWORD status{};
    DWORD done{};
#else
    std::mutex mutex;
    std::condition_variable wake;
    std::thread worker;
    bool pending = false;
    bool writing = false;
    bool stopping = false;

    void run(const File& data) {
        std::unique_lock lock(mutex);
        for (;;) {
            wake.wait(lock, [&] { return pending || stopping; });
            if (stopping) return;
            lock.unlock();
            try {
                data.exact(writing, std::uint64_t(batch.front().slot) * page_size,
                           bytes.data(), batch.size() * page_size);
            } catch (...) {
                error = std::current_exception();
            }
            lock.lock();
            pending = false;
            wake.notify_one();
        }
    }

    ~Buffer() {
        if (!worker.joinable()) return;
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        wake.notify_one();
        worker.join();
    }
#endif
};
} // namespace

struct Files::Impl {
    fs::path dir;
    File data, wal;
    std::array<Buffer, 2> ring;
#ifdef _WIN32
    File port;
#endif

    Impl(const fs::path& directory, bool direct) : dir(directory) {
        fs::create_directories(dir);
        data.open(dir / "blocks.bin", true, direct);
        fs::remove(dir / "index.next");
        wal.open(dir / "index.wal", false, false);
#ifdef _WIN32
        port.h = CreateIoCompletionPort(data.h, nullptr, 0, 1);
        if (!port.h) fail("CreateIoCompletionPort");
#else
        sync_directory(dir);
        sync_directory(dir.has_parent_path() ? dir.parent_path() : fs::path("."));
        for (auto& b : ring) b.worker = std::thread([this, &b] { b.run(data); });
#endif
    }

    void submit(Buffer& b, bool writing) {
#ifdef _WIN32
        const auto offset = std::uint64_t(b.batch.front().slot) * page_size;
        b.request = {};
        b.request.Offset = static_cast<DWORD>(offset);
        b.request.OffsetHigh = static_cast<DWORD>(offset >> 32);
        const auto amount = static_cast<DWORD>(b.batch.size() * page_size);
        const BOOL ok = writing
            ? WriteFile(data.h, b.bytes.data(), amount, nullptr, &b.request)
            : ReadFile(data.h, b.bytes.data(), amount, nullptr, &b.request);
        if (!ok && GetLastError() != ERROR_IO_PENDING) fail("submit data I/O");
        // Successful synchronous completions also queue an IOCP packet.
        b.pending = true;
#else
        std::lock_guard lock(b.mutex);
        b.writing = writing;
        b.pending = true;
        b.wake.notify_one();
#endif
    }

    void wait(Buffer& b) {
#ifdef _WIN32
        while (b.pending) {
            ULONG_PTR key;
            DWORD done{};
            OVERLAPPED* request = nullptr;
            const BOOL ok = GetQueuedCompletionStatus(port.h, &done, &key, &request, INFINITE);
            if (!request) fail("GetQueuedCompletionStatus");
            auto& completed = request == &ring[0].request ? ring[0] : ring[1];
            completed.status = ok ? ERROR_SUCCESS : GetLastError();
            completed.done = done;
            completed.pending = false;
        }
        if (b.status != ERROR_SUCCESS) fail("data completion", b.status);
        if (b.done != b.batch.size() * page_size) throw Corruption("short data completion");
#else
        std::unique_lock lock(b.mutex);
        b.wake.wait(lock, [&] { return !b.pending; });
        if (b.error) std::rethrow_exception(b.error);
#endif
    }

    void transfer(bool writing, std::span<const Transfer> plan, std::span<std::byte> blob) {
        auto finish = [&](Buffer& b) {
            if (b.batch.empty()) return;
            wait(b);
            if (!writing) {
                const auto* p = b.bytes.data();
                for (const auto& item : b.batch) {
                    if (fingerprint(Sector(p, page_size)) != item.expected)
                        throw Corruption("page failed CRC32C or XXH3 verification");
                    std::memcpy(blob.data() + item.offset, p, page_size);
                    p += page_size;
                }
            }
            b.batch = {};
        };

        try {
            std::size_t next = 0;
            while (!plan.empty()) {
                auto& b = ring[next];
                next ^= 1;
                finish(b);
                std::size_t count = 1;
                while (count < std::min(plan.size(), batch_pages) &&
                       plan[count].slot == plan[count-1].slot + 1) ++count;
                b.batch = plan.first(count);
                plan = plan.subspan(count);
                if (writing) {
                    auto* p = b.bytes.data();
                    for (const auto& item : b.batch) {
                        std::memcpy(p, blob.data() + item.offset, page_size);
                        p += page_size;
                    }
                }
                submit(b, writing);
            }
            for (auto& b : ring) finish(b);
        } catch (...) {
            // No plan, payload or buffer may be released while a peer is still in flight.
            for (auto& b : ring) {
                if (b.batch.empty()) continue;
                try { wait(b); } catch (...) {}
                b.batch = {};
                b.error = nullptr;
            }
            throw;
        }
    }
};

Files::Files(const fs::path& dir, bool direct) : impl_(std::make_unique<Impl>(dir, direct)) {}
Files::~Files() = default;
std::uint64_t Files::data_size() const { return impl_->data.size(); }
std::uint64_t Files::wal_size() const { return impl_->wal.size(); }
void Files::trim_data(std::uint64_t size) { impl_->data.resize(size); }
void Files::seal_wal(std::uint64_t valid_size) {
    // Even an intact last record can be dirty in the OS cache after process
    // death. Make the accepted state durable before freeing any old slots.
    if (valid_size != impl_->wal.size()) impl_->wal.resize(valid_size);
    else impl_->wal.sync();
}
void Files::read_wal(std::uint64_t offset, std::span<std::byte> target) {
    impl_->wal.exact(false, offset, target.data(), target.size());
}
void Files::append_wal(std::uint64_t offset, std::span<const std::byte> record) {
    impl_->wal.write_wal(offset, record);
}
void Files::replace_wal(std::span<const std::byte> record) {
    const auto next = impl_->dir / "index.next";
    const auto path = impl_->dir / "index.wal";
    File temp;
    temp.open(next, false, false, true);
    temp.write_wal(0, record);
    temp.close();
    impl_->wal.close();
#ifdef _WIN32
    if (!MoveFileExW(next.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        fail("replace WAL");
#else
    fs::rename(next, path);
    sync_directory(impl_->dir);
#endif
    impl_->wal.open(path, false, false);
}
void Files::write_pages(std::span<const Transfer> plan, std::span<std::byte> source) {
    if (plan.empty()) return;
    impl_->transfer(true, plan, source);
    impl_->data.sync();
}
void Files::read_pages(std::span<const Transfer> plan, std::span<std::byte> destination) {
    impl_->transfer(false, plan, destination);
}
} // namespace kv::detail
