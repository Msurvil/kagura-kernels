#include "gguf/io.hpp"

#include <limits>
#include <utility>

namespace gguf {

FileInput::FileInput(const std::filesystem::path& path)
    : size_(std::filesystem::file_size(path)) {
    if (size_ > std::numeric_limits<std::int64_t>::max()) throw Error("input too large");
#ifdef _WIN32
    file_ = ::_wfopen(path.c_str(), L"rb");
#else
    file_ = std::fopen(path.c_str(), "rb");
#endif
    if (!file_) throw Error("cannot open input file");
}

FileInput::~FileInput() { std::fclose(file_); }

void FileInput::read_at(std::uint64_t offset, std::span<std::byte> dst) const {
    if (offset > size_ || dst.size() > size_ - offset) throw Error("read past end of input");
    if (position_ != offset) {
#ifdef _WIN32
        const auto result = ::_fseeki64(file_, static_cast<std::int64_t>(offset), SEEK_SET);
#else
        const auto result = ::fseeko(file_, static_cast<off_t>(offset), SEEK_SET);
#endif
        if (result != 0) throw Error("input seek failed");
    }
    if (!dst.empty() && std::fread(dst.data(), 1, dst.size(), file_) != dst.size())
        throw Error("short read from input");
    position_ = offset + dst.size();
}

FileOutput::FileOutput(const std::filesystem::path& path) : path_(path) {
#ifdef _WIN32
    file_ = ::_wfopen(path.c_str(), L"wbx");
#else
    file_ = std::fopen(path.c_str(), "wbx");
#endif
    if (!file_) throw Error("cannot create output file exclusively (check path and permissions)");
}

FileOutput::~FileOutput() {
    if (file_) std::fclose(file_);
    if (!committed_) {
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
    }
}

void FileOutput::write(std::span<const std::byte> src) {
    if (!file_ || failed_) throw Error("output is closed or failed");
    if (!src.empty() && std::fwrite(src.data(), 1, src.size(), file_) != src.size()) {
        failed_ = true;
        throw Error("short write to output");
    }
}

void FileOutput::close() {
    if (file_ && std::fclose(std::exchange(file_, nullptr)) != 0) failed_ = true;
    if (failed_) throw Error("output write or close failed");
}

void FileOutput::commit() {
    close();
    committed_ = true;
}

} // namespace gguf
