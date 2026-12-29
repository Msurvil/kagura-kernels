#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "detail.hpp"

#include <algorithm>
#include <atomic>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>

namespace mxr {
namespace fs = std::filesystem;
namespace {

#ifdef _WIN32
using Handle = HANDLE;
const Handle invalid_handle = INVALID_HANDLE_VALUE;
[[noreturn]] void fail(const char* operation) {
    throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), operation);
}
#else
using Handle = int;
constexpr Handle invalid_handle = -1;
static_assert(sizeof(off_t) >= 8);
[[noreturn]] void fail(const char* operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}
#endif

class NativeFile {
    Handle handle_ = invalid_handle;

public:
    NativeFile() = default;
    NativeFile(const NativeFile&) = delete;
    NativeFile& operator=(const NativeFile&) = delete;
    ~NativeFile() { close(); }

    void open_input(const fs::path& path) {
#ifdef _WIN32
        handle_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                              nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
#else
        handle_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
#endif
        if (handle_ == invalid_handle) fail("open input");
    }

    // A collision on a one-shot temporary is retried with a fresh name.
    bool open_staging(const fs::path& path, bool resume) {
#ifdef _WIN32
        handle_ = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                              resume ? OPEN_ALWAYS : CREATE_NEW,
                              FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (handle_ == invalid_handle) {
            if (!resume && GetLastError() == ERROR_FILE_EXISTS) return false;
            fail("open staging file");
        }
        if (resume) {
            BY_HANDLE_FILE_INFORMATION info{};
            if (!GetFileInformationByHandle(handle_, &info)) fail("inspect staging file");
            if ((info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) || info.nNumberOfLinks != 1)
                throw std::runtime_error("unsafe resume file");
        }
#else
        const int flags = O_CREAT | O_CLOEXEC | O_RDWR | O_NOFOLLOW | (resume ? 0 : O_EXCL);
        handle_ = ::open(path.c_str(), flags, 0666);
        if (handle_ == invalid_handle) {
            if (!resume && errno == EEXIST) return false;
            fail("open staging file");
        }
        if (resume) {
            struct stat info{};
            if (::fstat(handle_, &info) != 0) fail("inspect staging file");
            if (!S_ISREG(info.st_mode) || info.st_nlink != 1)
                throw std::runtime_error("unsafe resume file");
            if (::flock(handle_, LOCK_EX | LOCK_NB) != 0) fail("lock staging file");
        }
#endif
        return true;
    }

    std::uint64_t size() const {
#ifdef _WIN32
        LARGE_INTEGER length{};
        if (!GetFileSizeEx(handle_, &length)) fail("get size");
        return static_cast<std::uint64_t>(length.QuadPart);
#else
        struct stat info{};
        if (::fstat(handle_, &info) != 0) fail("get size");
        return static_cast<std::uint64_t>(info.st_size);
#endif
    }

    template<class T>
    void transfer(std::uint64_t offset, std::span<T> bytes) const {
        constexpr std::uint64_t limit = std::numeric_limits<std::int64_t>::max();
        if (offset > limit || bytes.size() > limit - offset)
            throw std::out_of_range("file offset overflow");
        while (!bytes.empty()) {
            const auto count = std::min<std::size_t>(bytes.size(), 0x7ffff000u);
#ifdef _WIN32
            OVERLAPPED pos{};
            pos.Offset = static_cast<DWORD>(offset);
            pos.OffsetHigh = static_cast<DWORD>(offset >> 32);
            DWORD done = 0;
            if constexpr (std::is_const_v<T>) {
                if (!WriteFile(handle_, bytes.data(), static_cast<DWORD>(count), &done, &pos))
                    fail("write");
            } else {
                if (!ReadFile(handle_, bytes.data(), static_cast<DWORD>(count), &done, &pos))
                    fail("read");
            }
#else
            ssize_t result;
            do {
                if constexpr (std::is_const_v<T>)
                    result = ::pwrite(handle_, bytes.data(), count, static_cast<off_t>(offset));
                else
                    result = ::pread(handle_, bytes.data(), count, static_cast<off_t>(offset));
            } while (result < 0 && errno == EINTR);
            if (result < 0) fail("positioned file transfer");
            const auto done = static_cast<std::size_t>(result);
#endif
            if (done == 0) throw std::runtime_error("unexpected EOF or zero-byte write");
            bytes = bytes.subspan(done);
            offset += done;
        }
    }

    void resize(std::uint64_t length) {
        if (length > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
            throw std::length_error("file length overflow");
#ifdef _WIN32
        LARGE_INTEGER end{};
        end.QuadPart = static_cast<LONGLONG>(length);
        if (!SetFilePointerEx(handle_, end, nullptr, FILE_BEGIN) || !SetEndOfFile(handle_))
            fail("resize");
#else
        if (::ftruncate(handle_, static_cast<off_t>(length)) != 0) fail("resize");
#endif
    }

    void flush() {
#ifdef _WIN32
        if (!FlushFileBuffers(handle_)) fail("flush");
#else
        if (::fsync(handle_) != 0) fail("flush");
#endif
    }

    bool close() noexcept {
        auto h = std::exchange(handle_, invalid_handle);
        if (h == invalid_handle) return true;
#ifdef _WIN32
        return CloseHandle(h) != 0;
#else
        return ::close(h) == 0;
#endif
    }
};

} // namespace

struct FileSource::Impl {
    NativeFile file;
};

FileSource::FileSource(const fs::path& path) : impl_(std::make_unique<Impl>()) {
    impl_->file.open_input(path);
}
FileSource::~FileSource() = default;
std::uint64_t FileSource::size() const { return impl_->file.size(); }
void FileSource::read_at(std::uint64_t offset, Buffer bytes) const {
    impl_->file.transfer(offset, bytes);
}

namespace detail {

void check_paths(const fs::path& other, const fs::path& output) {
    if (output.filename().empty() || (fs::exists(output) && !fs::is_regular_file(output)))
        throw std::invalid_argument("expected a file destination");
    const auto a = fs::weakly_canonical(fs::absolute(other));
    const auto b = fs::weakly_canonical(fs::absolute(output));
    bool same = a == b;
#ifdef _WIN32
    same = CompareStringOrdinal(a.c_str(), -1, b.c_str(), -1, TRUE) == CSTR_EQUAL;
#endif
    if (same || (fs::exists(other) && fs::exists(output) && fs::equivalent(other, output)))
        throw std::invalid_argument("output path aliases another file");
}

struct StagedFile::Impl {
    NativeFile file;
    fs::path destination;
    fs::path staging;
    bool cleanup = false;
};

StagedFile::StagedFile(const fs::path& destination, bool resume)
    : impl_(std::make_unique<Impl>()) {
    auto& s = *impl_;
    s.destination = destination;
    if (resume) {
        s.staging = destination;
        s.staging += ".part";
        s.file.open_staging(s.staging, true);
        return;
    }
#ifdef _WIN32
    const auto pid = GetCurrentProcessId();
#else
    const auto pid = ::getpid();
#endif
    static std::atomic<unsigned> counter{0};
    for (int attempt = 0; attempt < 128; ++attempt) {
        s.staging = destination;
        s.staging += ".tmp." + std::to_string(pid) + "." + std::to_string(counter++);
        if (s.file.open_staging(s.staging, false)) {
            s.cleanup = true;
            return;
        }
    }
    throw std::runtime_error("unable to reserve a staging filename");
}

StagedFile::~StagedFile() {
    if (impl_->cleanup) {
        impl_->file.close();
        std::error_code ignored;
        fs::remove(impl_->staging, ignored);
    }
}

std::uint64_t StagedFile::size() const { return impl_->file.size(); }
void StagedFile::read_at(std::uint64_t offset, Buffer bytes) const {
    impl_->file.transfer(offset, bytes);
}
void StagedFile::write_at(std::uint64_t offset, Bytes bytes) {
    impl_->file.transfer(offset, bytes);
}
void StagedFile::resize(std::uint64_t bytes) { impl_->file.resize(bytes); }

void StagedFile::prepare() {
    impl_->file.flush();
#ifdef _WIN32
    if (!impl_->file.close()) fail("close staging file");
#endif
}

void StagedFile::publish() {
#ifdef _WIN32
    if (!MoveFileExW(impl_->staging.c_str(), impl_->destination.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        fail("publish output");
#else
    if (::rename(impl_->staging.c_str(), impl_->destination.c_str()) != 0)
        fail("publish output");
#endif
    impl_->cleanup = false;
}

} // namespace detail
} // namespace mxr
