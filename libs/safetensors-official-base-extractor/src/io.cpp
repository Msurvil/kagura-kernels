#include "io.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <system_error>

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

namespace base_extractor::detail {
namespace {
[[noreturn]] void io_error(const char* action, const fs::path& path) {
    const int code = errno;
    throw fs::filesystem_error(action, path, std::error_code(code, std::generic_category()));
}

void replace_file(const fs::path& temp, const fs::path& path) {
#ifdef _WIN32
    if (!MoveFileExW(temp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const auto error = std::error_code(static_cast<int>(GetLastError()), std::system_category());
        throw fs::filesystem_error("publish", temp, path, error);
    }
#else
    fs::rename(temp, path);
    const auto dir = path.parent_path();
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (fd == -1) io_error("open directory", dir);
    const int result = ::fsync(fd);
    const int code = errno;
    ::close(fd);
    if (result != 0) {
        throw fs::filesystem_error("sync directory", dir, std::error_code(code, std::generic_category()));
    }
#endif
}
} // namespace

std::ifstream open_input(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path.string());
    return file;
}

void read_exact(std::istream& input, char* data, std::size_t count) {
    if (!input.read(data, static_cast<std::streamsize>(count))) throw std::runtime_error("short read");
}

void seek(std::istream& input, std::uint64_t offset) {
    if (offset > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()) ||
        !input.seekg(static_cast<std::streamoff>(offset))) throw std::runtime_error("invalid seek");
}

AtomicFile::AtomicFile(const fs::path& path) : path_(path), temp_(path) {
    temp_ += ".tmp";
    const auto status = fs::symlink_status(temp_);
    if (fs::exists(status)) {
        if (!fs::is_regular_file(status)) throw std::runtime_error("unsafe temporary path " + temp_.string());
        fs::remove(temp_);
    }
#ifdef _WIN32
#ifdef _MSC_VER
    if (_wfopen_s(&file_, temp_.c_str(), L"wbx") != 0) file_ = nullptr;
#else
    file_ = _wfopen(temp_.c_str(), L"wbx");
#endif
#else
    file_ = std::fopen(temp_.c_str(), "wbx");
#endif
    if (!file_) io_error("create temporary file", temp_);
    std::setvbuf(file_, nullptr, _IONBF, 0);
}

AtomicFile::~AtomicFile() {
    if (file_) std::fclose(file_);
    if (!committed_) {
        std::error_code ignored;
        fs::remove(temp_, ignored);
    }
}

void AtomicFile::write(std::string_view bytes) {
    while (!bytes.empty()) {
        const auto n = std::min(bytes.size(), Transfer::chunk);
        if (std::fwrite(bytes.data(), 1, n, file_) != n) io_error("write", temp_);
        bytes.remove_prefix(n);
    }
}

void AtomicFile::commit() {
    if (std::fflush(file_) != 0) io_error("flush", temp_);
#ifdef _WIN32
    if (_commit(_fileno(file_)) != 0) io_error("sync", temp_);
#else
    if (::fsync(::fileno(file_)) != 0) io_error("sync", temp_);
#endif
    const int result = std::fclose(file_);
    file_ = nullptr;
    if (result != 0) io_error("close", temp_);
    replace_file(temp_, path_);
    committed_ = true;
}

void publish(const fs::path& path, std::string_view data) {
    AtomicFile file(path);
    file.write(data);
    file.commit();
}

Transfer::Transfer(AtomicFile* output) : output_(output), worker_(&Transfer::consume, this) {}

Transfer::~Transfer() { stop(); }

void Transfer::append(std::string_view prefix) {
    while (!prefix.empty()) {
        const auto n = std::min(chunk - used_, prefix.size());
        std::memcpy(active_ + used_, prefix.data(), n);
        used_ += n;
        prefix.remove_prefix(n);
        if (used_ == chunk) flush();
    }
}

void Transfer::read(std::istream& input, std::uint64_t size, Sha256* tensor) {
    while (size) {
        const auto n = static_cast<std::size_t>(std::min<std::uint64_t>(chunk - used_, size));
        read_exact(input, active_ + used_, n);
        if (tensor) tensor->update({active_ + used_, n});
        used_ += n;
        size -= n;
        if (used_ == chunk) flush();
    }
}

void Transfer::flush() {
    if (!used_) return;
    const std::string_view bytes(active_, used_);
    if (output_) output_->write(bytes);
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [this] { return pending_.empty() || failure_; });
    if (failure_) std::rethrow_exception(failure_);
    pending_ = bytes;
    active_ = active_ == pool_.get() ? pool_.get() + chunk : pool_.get();
    used_ = 0;
    changed_.notify_one();
}

void Transfer::consume() {
    std::unique_lock lock(mutex_);
    for (;;) {
        changed_.wait(lock, [this] { return stopping_ || !pending_.empty(); });
        if (pending_.empty()) return;
        const auto bytes = pending_;
        lock.unlock();
        try {
            file_hash_.update(bytes);
        } catch (...) {
            lock.lock();
            failure_ = std::current_exception();
            changed_.notify_one();
            return;
        }
        lock.lock();
        pending_ = {};
        changed_.notify_one();
    }
}

void Transfer::stop() {
    if (!worker_.joinable()) return;
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    changed_.notify_one();
    worker_.join();
}

std::string Transfer::finish() {
    flush();
    stop();
    if (failure_) std::rethrow_exception(failure_);
    return file_hash_.hex();
}

} // namespace base_extractor::detail
