#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "kvwal/storage.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <system_error>

namespace kvwal {
namespace {

using Offset = std::uint64_t;
using Path = std::filesystem::path;
constexpr auto max_offset = static_cast<Offset>(std::numeric_limits<std::int64_t>::max());

[[noreturn]] void io_error(const char* operation) {
#ifdef _WIN32
    const auto error = static_cast<int>(GetLastError());
    throw std::system_error(error, std::system_category(), operation);
#else
    const int error = errno;
    throw std::system_error(error, std::generic_category(), operation);
#endif
}

class Handle {
#ifdef _WIN32
    HANDLE fd_ = INVALID_HANDLE_VALUE;
    void seek(Offset offset) {
        LARGE_INTEGER pos{};
        pos.QuadPart = static_cast<LONGLONG>(offset);
        if (!SetFilePointerEx(fd_, pos, nullptr, FILE_BEGIN)) io_error("seek");
    }
#else
    int fd_ = -1;
#endif

public:
    Handle() = default;
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle() { close(); }

    void close() noexcept {
#ifdef _WIN32
        if (fd_ != INVALID_HANDLE_VALUE) CloseHandle(fd_);
        fd_ = INVALID_HANDLE_VALUE;
#else
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
#endif
    }

    void open(const Path& path, File file) {
#ifdef _WIN32
        fd_ = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                          file == File::staging ? CREATE_ALWAYS : OPEN_ALWAYS,
                          FILE_ATTRIBUTE_NORMAL, nullptr);
        if (fd_ == INVALID_HANDLE_VALUE) io_error("open");
#else
        const int flags = O_RDWR | O_CREAT | O_CLOEXEC | (file == File::staging ? O_TRUNC : 0);
        fd_ = ::open(path.c_str(), flags, 0600);
        if (fd_ < 0) io_error("open");
        if (file == File::slab && ::flock(fd_, LOCK_EX | LOCK_NB) != 0) io_error("lock slab");
#endif
    }

    Offset size() const {
#ifdef _WIN32
        LARGE_INTEGER len{};
        if (!GetFileSizeEx(fd_, &len)) io_error("file size");
        return static_cast<Offset>(len.QuadPart);
#else
        struct stat info{};
        if (::fstat(fd_, &info) != 0) io_error("file size");
        return static_cast<Offset>(info.st_size);
#endif
    }

    void resize(Offset bytes) {
        if (bytes > max_offset) throw std::length_error("file too large");
#ifdef _WIN32
        seek(bytes);
        if (!SetEndOfFile(fd_)) io_error("resize");
#else
        if (::ftruncate(fd_, static_cast<off_t>(bytes)) != 0) io_error("resize");
#endif
    }

    void transfer(Offset offset, std::byte* out, const std::byte* in, std::size_t bytes) {
        if (offset > max_offset || bytes > max_offset - offset)
            throw std::length_error("transfer outside file range");
#ifdef _WIN32
        seek(offset);
#endif
        while (bytes) {
            const auto part = std::min<std::size_t>(bytes, 1U << 30);
#ifdef _WIN32
            DWORD done = 0;
            const auto n = static_cast<DWORD>(part);
            if (!(out ? ReadFile(fd_, out, n, &done, nullptr)
                      : WriteFile(fd_, in, n, &done, nullptr))) io_error("transfer");
#else
            const auto pos = static_cast<off_t>(offset);
            const auto done = out ? ::pread(fd_, out, part, pos) : ::pwrite(fd_, in, part, pos);
            if (done < 0) {
                if (errno == EINTR) continue;
                io_error("transfer");
            }
#endif
            if (done == 0) throw std::runtime_error("short transfer");
            const auto nbytes = static_cast<std::size_t>(done);
            bytes -= nbytes;
            offset += nbytes;
            if (out) out += nbytes;
            else in += nbytes;
        }
    }

    void sync() {
#ifdef _WIN32
        if (!FlushFileBuffers(fd_)) io_error("flush");
#else
        while (::fsync(fd_) != 0) {
            if (errno != EINTR) io_error("flush");
        }
#endif
    }
};

class Disk final : public Storage {
    std::array<Handle, 3> files_;
    Path directory_, wal_, staging_;

    Handle& handle(File file) { return files_[static_cast<unsigned>(file)]; }

    void open_logs() {
        handle(File::wal).open(wal_, File::wal);
        handle(File::staging).open(staging_, File::staging);
#ifndef _WIN32
        const int dir = ::open(directory_.c_str(), O_DIRECTORY | O_RDONLY | O_CLOEXEC);
        if (dir < 0) io_error("open directory");
        const int result = ::fsync(dir);
        const int error = errno;
        ::close(dir);
        if (result != 0) throw std::system_error(error, std::generic_category(), "sync directory");
#endif
    }

public:
    explicit Disk(const Path& directory)
        : directory_(std::filesystem::absolute(directory)),
          wal_(directory_ / "cache.wal"), staging_(directory_ / "cache.tmp") {
        handle(File::slab).open(directory_ / "cache.slab", File::slab);
        open_logs();
    }

    Offset size(File file) override { return handle(file).size(); }
    void resize(File file, Offset bytes) override { handle(file).resize(bytes); }
    void sync(File file) override { handle(file).sync(); }
    void read(File file, Offset offset, std::span<std::byte> out) override {
        handle(file).transfer(offset, out.data(), nullptr, out.size());
    }
    void write(File file, Offset offset, std::span<const std::byte> in) override {
        handle(file).transfer(offset, nullptr, in.data(), in.size());
    }
    void replace_wal() override {
        handle(File::wal).close();
        handle(File::staging).close();
#ifdef _WIN32
        if (!MoveFileExW(staging_.c_str(), wal_.c_str(),
                         MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            io_error("replace WAL");
#else
        if (::rename(staging_.c_str(), wal_.c_str()) != 0) io_error("replace WAL");
#endif
        open_logs();
    }
};

} // namespace

std::unique_ptr<Storage> open_directory(const std::filesystem::path& directory) {
    return std::make_unique<Disk>(directory);
}

std::vector<std::byte>& MemoryStorage::image(File file) noexcept {
    return files_[static_cast<unsigned>(file)];
}

std::uint64_t MemoryStorage::size(File file) { return image(file).size(); }

void MemoryStorage::read(File file, Offset offset, std::span<std::byte> out) {
    auto& data = image(file);
    if (offset > data.size() || out.size() > data.size() - offset)
        throw std::runtime_error("short memory read");
    if (!out.empty()) std::memcpy(out.data(), data.data() + offset, out.size());
}

void MemoryStorage::write(File file, Offset offset, std::span<const std::byte> in) {
    auto& data = image(file);
    if (offset > data.max_size() || in.size() > data.max_size() - offset)
        throw std::length_error("memory file too large");
    if (in.empty()) return;
    if (offset + in.size() > data.size()) resize(file, offset + in.size());
    std::memcpy(data.data() + offset, in.data(), in.size());
}

void MemoryStorage::resize(File file, Offset bytes) {
    auto& data = image(file);
    if (bytes > data.max_size()) throw std::length_error("memory file too large");
    data.resize(static_cast<std::size_t>(bytes));
}

void MemoryStorage::replace_wal() {
    image(File::wal).swap(image(File::staging));
    image(File::staging).clear();
}

} // namespace kvwal
