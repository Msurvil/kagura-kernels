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
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "internal.hpp"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace ckpt::detail {
namespace {
namespace fs = std::filesystem;

[[noreturn]] void io_error(const char* operation) {
#ifdef _WIN32
    const int code = static_cast<int>(GetLastError());
#else
    const int code = errno;
#endif
    throw std::system_error(code, std::system_category(), operation);
}

std::string filename(std::uint64_t step) {
    auto digits = std::to_string(step);
    if (digits.size() < 4) digits.insert(0, 4 - digits.size(), '0');
    return "step_" + digits + ".ckpt";
}

#ifndef _WIN32
void sync_fd(int fd) {
    while (::fsync(fd) < 0)
        if (errno != EINTR) io_error("fsync checkpoint");
}

void sync_directory(const fs::path& directory) {
    const int fd = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) io_error("open checkpoint directory");
    try {
        sync_fd(fd);
    } catch (...) {
        ::close(fd);
        throw;
    }
    if (::close(fd) < 0) io_error("close checkpoint directory");
}
#endif

// Exclusive creation avoids following a link left at the temporary path.
class TempFile {
public:
    explicit TempFile(const fs::path& target) : path_(target) {
        path_ += ".tmp";
#ifdef _WIN32
        if (!DeleteFileW(path_.c_str()) && GetLastError() != ERROR_FILE_NOT_FOUND)
            io_error("remove stale temporary checkpoint");
        file_ = CreateFileW(path_.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) io_error("create temporary checkpoint");
#else
        if (::unlink(path_.c_str()) < 0 && errno != ENOENT)
            io_error("remove stale temporary checkpoint");
        file_ = ::open(path_.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
        if (file_ < 0) io_error("create temporary checkpoint");
#endif
    }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;

    ~TempFile() {
#ifdef _WIN32
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
        if (!renamed_) DeleteFileW(path_.c_str());
#else
        if (file_ >= 0) ::close(file_);
        if (!renamed_) ::unlink(path_.c_str());
#endif
    }

    void write(ByteView bytes) {
        while (!bytes.empty()) {
            const auto chunk = std::min<std::size_t>(bytes.size(), 64u << 20);
#ifdef _WIN32
            DWORD written = 0;
            if (!WriteFile(file_, bytes.data(), static_cast<DWORD>(chunk), &written, nullptr))
                io_error("write checkpoint");
#else
            const auto written = ::write(file_, bytes.data(), chunk);
            if (written < 0) {
                if (errno == EINTR) continue;
                io_error("write checkpoint");
            }
#endif
            if (written == 0) throw std::runtime_error("No progress writing checkpoint");
            bytes = bytes.subspan(static_cast<std::size_t>(written));
        }
    }

    void commit(const fs::path& target) {
#ifdef _WIN32
        if (!FlushFileBuffers(file_)) io_error("flush checkpoint");
        if (!CloseHandle(std::exchange(file_, INVALID_HANDLE_VALUE))) io_error("close checkpoint");
        if (!MoveFileExW(path_.c_str(), target.c_str(),
                         MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            io_error("rename checkpoint");
#else
        sync_fd(file_);
        if (::close(std::exchange(file_, -1)) < 0) io_error("close checkpoint");
        if (std::rename(path_.c_str(), target.c_str()) < 0) io_error("rename checkpoint");
#endif
        renamed_ = true;
#ifndef _WIN32
        sync_directory(target.parent_path());
#endif
    }

private:
    fs::path path_;
    bool renamed_ = false;
#ifdef _WIN32
    HANDLE file_;
#else
    int file_;
#endif
};
} // namespace

HostBuffer::HostBuffer(std::size_t capacity, bool pin) : capacity_(capacity), pinned_(pin) {
#ifdef _WIN32
    data_ = static_cast<std::byte*>(VirtualAlloc(nullptr, capacity, MEM_RESERVE | MEM_COMMIT,
                                                PAGE_READWRITE));
    if (!data_) io_error("allocate staging buffer");
    if (pin && !VirtualLock(data_, capacity)) {
        const auto code = GetLastError();
        VirtualFree(data_, 0, MEM_RELEASE);
        throw std::system_error(static_cast<int>(code), std::system_category(), "VirtualLock");
    }
#else
    void* region = ::mmap(nullptr, capacity, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (region == MAP_FAILED) io_error("allocate staging buffer");
    data_ = static_cast<std::byte*>(region);
    if (pin && ::mlock(data_, capacity) < 0) {
        const int code = errno;
        ::munmap(data_, capacity);
        throw std::system_error(code, std::system_category(), "mlock");
    }
#endif
    // Fault in all pages before the first training step.
    std::memset(data_, 0, capacity_);
}

HostBuffer::~HostBuffer() {
#ifdef _WIN32
    if (pinned_) VirtualUnlock(data_, capacity_);
    VirtualFree(data_, 0, MEM_RELEASE);
#else
    if (pinned_) ::munlock(data_, capacity_);
    ::munmap(data_, capacity_);
#endif
}

std::vector<Candidate> candidates(const fs::path& directory) {
    std::vector<Candidate> result;
    for (const auto& entry : fs::directory_iterator(directory)) {
        const auto encoded = entry.path().filename().u8string();
        const std::string_view name{reinterpret_cast<const char*>(encoded.data()), encoded.size()};
        if (!name.starts_with("step_") || !name.ends_with(".ckpt") ||
            name.size() < 14 || name.size() > 30)
            continue;
        std::uint64_t step{};
        const auto end = name.data() + name.size() - 5;
        const auto parsed = std::from_chars(name.data() + 5, end, step);
        if (parsed.ec != std::errc{} || parsed.ptr != end || name != filename(step)) continue;
        if (fs::is_regular_file(entry.symlink_status())) result.push_back({step, entry.path()});
    }
    std::sort(result.begin(), result.end(), [](const Candidate& a, const Candidate& b) {
        return a.step > b.step;
    });
    return result;
}

void publish(const SaverOptions& options, std::uint64_t step, ByteView header,
             ByteView descriptors, ByteView payload) {
    const auto target = options.directory / filename(step);
    TempFile temp(target);
    temp.write(header);
    temp.write(descriptors);
    temp.write(payload);
    temp.commit(target);

    if (options.keep_last_k != 0) {
        const auto files = candidates(options.directory);
        for (auto i = options.keep_last_k; i < files.size(); ++i)
            fs::remove(files[i].path);
    }
}

} // namespace ckpt::detail
