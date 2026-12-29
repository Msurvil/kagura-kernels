#pragma once

#include <stgguf/pipeline.hpp>
#include <stgguf/sha256.hpp>
#include <cstdio>
#include <stdexcept>

namespace stgguf::detail {
namespace fs = std::filesystem;
using Byte = std::uint8_t;
using Bytes = std::span<Byte>;
using View = std::span<const Byte>;
constexpr std::uint64_t max_position = 0x7fffffffffffffffULL;
constexpr std::size_t alignment = 32;

inline std::uint64_t add(std::uint64_t a, std::uint64_t b) {
    if (a > max_position || b > max_position - a) throw std::overflow_error("file offset overflow");
    return a + b;
}

inline std::uint64_t aligned(std::uint64_t n) {
    return add(n, (alignment - n % alignment) % alignment);
}

inline View bytes(std::string_view str) {
    return {reinterpret_cast<const Byte*>(str.data()), str.size()};
}

enum class Mode { read, create, update };

class File {
public:
    File(const fs::path& path, Mode mode);
    ~File();
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    void read(Bytes data);
    void write(View data);
    void truncate(std::uint64_t size);
    void seek(std::uint64_t position);
    void sync();
    void close();
private:
    std::FILE* file_;
};

void publish(const fs::path& from, const fs::path& to);
void sync_parent(const fs::path& path);

struct Stamp {
    std::uint64_t size;
    fs::file_time_type modified;
    bool operator==(const Stamp&) const = default;
};
Stamp stamp(const fs::path& path);

struct Tensor {
    char label[64];
    Byte length, rank;
    DType source, output;
    std::uint32_t shard;
    std::uint64_t shape[4];
    std::uint64_t elements, input_offset, output_offset;

    std::string_view key() const { return {label, length}; }
    std::uint64_t source_size() const { return byte_count(source, elements); }
    std::uint64_t output_size() const { return byte_count(output, elements); }
    std::uint64_t inner() const { return rank ? shape[rank - 1] : 1; }
};

struct Workspace {
    std::array<Byte, max_header_bytes> arena;
    std::array<Tensor, max_tensors> tensors;
    std::array<std::uint32_t, max_tensors> order;
    std::array<std::string_view, 8192> metadata;
    std::array<Stamp, max_shards> stamps;
    std::array<Byte, 16384> writer;
    std::size_t count = 0;
    std::uint64_t payload_end = 0;
    std::span<Tensor> list() { return {tensors.data(), count}; }
};
static_assert(sizeof(Workspace) <= memory_limit);
static_assert(max_header_bytes % (2 * 32 * 4) == 0);

struct Hashes {
    Digest source, output;
};
std::uint64_t gguf_header(Workspace& work, File& file, bool verify);
void ledger_row(Workspace& work, File& file, const Tensor& tensor, std::uint64_t base, const Hashes& hashes);

Digest plan(Workspace& work, std::span<const fs::path> paths, Target target);
} // namespace stgguf::detail
