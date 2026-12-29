#include <mxfp4/io.hpp>

#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace mxfp4 {
namespace {

void check_range(std::uint64_t size, std::uint64_t offset, std::size_t count) {
    if (offset > size || count > size - offset)
        throw std::out_of_range("I/O range exceeds buffer or file");
}

std::streamsize stream_count(std::size_t count) {
    if (count > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()))
        throw std::length_error("I/O request too large");
    return static_cast<std::streamsize>(count);
}

} // namespace

void MemoryReader::read(std::uint64_t offset, MutableBytes destination) {
    check_range(size(), offset, destination.size());
    if (!destination.empty())
        std::memcpy(destination.data(), bytes_.data() + offset, destination.size());
}

void MemoryWriter::write(Bytes source) {
    check_range(buffer_.size(), position_, source.size());
    if (!source.empty())
        std::memcpy(buffer_.data() + position_, source.data(), source.size());
    position_ += source.size();
}

FileReader::FileReader(const std::filesystem::path& path)
    : file_(path, std::ios::binary | std::ios::ate) {
    const std::streamoff end = file_.tellg();
    if (end < 0) throw std::runtime_error("cannot open or size input file");
    length_ = static_cast<std::uint64_t>(end);
}

void FileReader::read(std::uint64_t offset, MutableBytes destination) {
    check_range(length_, offset, destination.size());
    file_.seekg(static_cast<std::streamoff>(offset));
    if (!destination.empty())
        file_.read(reinterpret_cast<char*>(destination.data()), stream_count(destination.size()));
    if (!file_) throw std::runtime_error("input seek or read failed");
}

FileWriter::FileWriter(const std::filesystem::path& path) {
#ifdef _WIN32
    _wfopen_s(&file_, path.c_str(), L"wbx");
#else
    file_ = std::fopen(path.c_str(), "wbx");
#endif
    if (!file_) throw std::runtime_error("cannot create new output file");
    std::setvbuf(file_, buffer_.data(), _IOFBF, buffer_.size());
}

FileWriter::~FileWriter() {
    if (file_) std::fclose(file_);
}

void FileWriter::write(Bytes source) {
    if (!file_) throw std::runtime_error("output file is closed");
    if (source.empty()) return;
    if (std::fwrite(source.data(), 1, source.size(), file_) != source.size() || std::ferror(file_))
        throw std::runtime_error("output write failed");
}

void FileWriter::close() {
    auto* handle = std::exchange(file_, nullptr);
    if (handle && std::fclose(handle)) throw std::runtime_error("output close failed");
}

} // namespace mxfp4
