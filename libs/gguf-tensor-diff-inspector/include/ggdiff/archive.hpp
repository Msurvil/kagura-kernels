#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

namespace ggdiff {

enum class Format { GGUF, Safetensors };

struct Tensor {
    std::string name;
    std::string dtype;
    std::vector<std::uint64_t> shape;  // Outer dimensions first.
    std::uint64_t elements = 0;
    std::uint64_t offset = 0;           // Absolute byte position.
    std::uint64_t bytes = 0;
};

class Archive {
public:
    explicit Archive(const std::filesystem::path& path);
    Format format() const noexcept { return format_; }
    std::span<const Tensor> tensors() const noexcept { return tensors_; }

    // Reads a contiguous file range. The stream is shared by successive calls.
    void read_at(std::uint64_t position, std::span<std::uint8_t> dest);

private:
    std::ifstream stream_;
    std::uint64_t size_ = 0;
    std::uint64_t next_ = 0;
    Format format_;
    std::vector<Tensor> tensors_;
};

} // namespace ggdiff
