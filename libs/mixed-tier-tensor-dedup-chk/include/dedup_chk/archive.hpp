#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

namespace dedup_chk {

struct Tensor {
    std::string name;
    std::vector<std::uint64_t> shape;
    std::uint32_t dtype = 0;
    std::uint64_t offset = 0; // Absolute file position, including for GGUF.
    std::uint64_t byte_length = 0;
};

// The input must stay unchanged while an Archive is in use. Its stream is
// seekable, so calls on the same instance must be serialized.
class Archive {
public:
    explicit Archive(const std::filesystem::path& path);
    [[nodiscard]] std::span<const Tensor> tensors() const noexcept { return tensors_; }
    [[nodiscard]] std::uint64_t file_size() const noexcept { return size_; }
    void read_at(std::uint64_t offset, std::span<std::byte> destination);

private:
    std::ifstream stream_;
    std::uint64_t size_;
    std::uint64_t next_;
    std::vector<Tensor> tensors_;
};

} // namespace dedup_chk
