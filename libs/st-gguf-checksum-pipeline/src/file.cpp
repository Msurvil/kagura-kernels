#include "internal.hpp"
#include <cerrno>
#include <system_error>
#include <utility>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace stgguf::detail {
namespace {
[[noreturn]] void fail(const char* action) {
    throw std::system_error(errno ? errno : EIO, std::generic_category(), action);
}
}

File::File(const fs::path& path, Mode mode) {
#ifdef _WIN32
    const auto flags = mode == Mode::read ? L"rb" : mode == Mode::create ? L"wb" : L"r+b";
    if (_wfopen_s(&file_, path.c_str(), flags) != 0) fail("open");
#else
    const auto flags = mode == Mode::read ? "rb" : mode == Mode::create ? "wb" : "r+b";
    file_ = std::fopen(path.c_str(), flags);
    if (!file_) fail("open");
#endif
    if (std::setvbuf(file_, nullptr, _IONBF, 0) != 0) {
        std::fclose(file_);
        throw std::runtime_error("cannot disable file buffering");
    }
}

File::~File() {
    if (file_) std::fclose(file_);
}

void File::read(Bytes data) {
    if (data.empty()) return;
    if (std::fread(data.data(), 1, data.size(), file_) != data.size()) {
        if (std::feof(file_)) throw std::runtime_error("unexpected end of file");
        fail("read");
    }
}

void File::write(View data) {
    if (!data.empty() && std::fwrite(data.data(), 1, data.size(), file_) != data.size()) fail("write");
}

void File::seek(std::uint64_t position) {
    if (position > max_position) throw std::overflow_error("seek overflow");
#ifdef _WIN32
    if (_fseeki64(file_, static_cast<__int64>(position), SEEK_SET)) fail("seek");
#else
    if (fseeko(file_, static_cast<off_t>(position), SEEK_SET)) fail("seek");
#endif
}

void File::truncate(std::uint64_t size) {
    seek(size);
#ifdef _WIN32
    if (_chsize_s(_fileno(file_), static_cast<__int64>(size))) fail("truncate");
#else
    if (ftruncate(fileno(file_), static_cast<off_t>(size))) fail("truncate");
#endif
}

void File::sync() {
    if (std::fflush(file_)) fail("flush");
#ifdef _WIN32
    if (_commit(_fileno(file_))) fail("sync");
#else
    if (fsync(fileno(file_))) fail("sync");
#endif
}

void File::close() {
    if (std::fclose(std::exchange(file_, nullptr))) fail("close");
}

void sync_parent(const fs::path& path) {
#ifdef _WIN32
    (void)path;
#else
    auto parent = path.parent_path();
    const int fd = ::open(parent.empty() ? "." : parent.c_str(), O_RDONLY | O_DIRECTORY);
    if (fd == -1) fail("open parent directory");
    const int result = fsync(fd);
    const int saved = errno;
    ::close(fd);
    if (result != 0) throw std::system_error(saved, std::generic_category(), "sync directory");
#endif
}

void publish(const fs::path& from, const fs::path& to) {
#ifdef _WIN32
    if (!MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), "rename");
#else
    if (std::rename(from.c_str(), to.c_str())) fail("rename");
    sync_parent(to);
#endif
}

Stamp stamp(const fs::path& path) {
    if (!fs::is_regular_file(path)) throw std::runtime_error("expected a regular input file");
    const auto size = fs::file_size(path);
    if (size > max_position) throw std::length_error("file too large");
    return {size, fs::last_write_time(path)};
}
} // namespace stgguf::detail
