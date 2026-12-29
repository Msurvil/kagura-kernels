#include "internal.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace ckpt {
namespace {
using namespace detail;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void read_exact(std::ifstream& input, std::span<std::byte> bytes) {
    while (!bytes.empty()) {
        const auto chunk = std::min<std::size_t>(bytes.size(), 64u << 20);
        input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(chunk));
        require(input.good(), "Short checkpoint read");
        bytes = bytes.subspan(chunk);
    }
}

bool zeros(ByteView bytes) {
    return std::all_of(bytes.begin(), bytes.end(), [](std::byte b) { return b == std::byte{}; });
}

std::uint64_t parse_tensor(ByteView d, Tensor& tensor) {
    const auto name_length = read_le<std::uint16_t>(d, 20);
    const auto rank = std::to_integer<unsigned>(d[23]);
    require(name_length <= max_name_bytes && rank <= max_rank, "Bad CKP1 name length or rank");
    require(zeros(d.subspan(dims_at + 8 * rank, name_at - dims_at - 8 * rank)) &&
            zeros(d.subspan(name_at + name_length)), "Bad CKP1 descriptor padding");
    tensor.name.assign(reinterpret_cast<const char*>(d.data() + name_at), name_length);
    tensor.dtype = static_cast<DType>(d[22]);
    tensor.shape.resize(rank);
    for (std::size_t j = 0; j < rank; ++j)
        tensor.shape[j] = read_le<std::uint64_t>(d, dims_at + j * 8);

    const auto length = read_le<std::uint64_t>(d, 8);
    require(valid_tensor(tensor.name, tensor.dtype, tensor.shape, length),
            "Inconsistent CKP1 tensor");
    return length;
}
} // namespace

Checkpoint CheckpointLoader::load(const std::filesystem::path& file, LoadLimits limits) {
    using namespace detail;
    require(file.extension() == ".ckpt", "Expected a committed .ckpt file");
    std::ifstream input(file, std::ios::binary | std::ios::ate);
    require(input.is_open(), "Could not open checkpoint");
    const std::streamoff end = input.tellg();
    require(end >= static_cast<std::streamoff>(sizeof(Header)), "Truncated CKP1 header");
    input.seekg(0);

    Header h;
    read_exact(input, h);
    require(std::memcmp(h.data(), "CKP1", 4) == 0 && read_le<std::uint16_t>(h, 4) == 1 &&
            read_le<std::uint16_t>(h, 6) == sizeof(Descriptor), "Unrecognized CKP1 format");
    require(crc32c(ByteView(h).first(60)) == read_le<std::uint32_t>(h, 60) &&
            zeros(ByteView(h).subspan(36, 4)) && zeros(ByteView(h).subspan(52, 8)),
            "Bad CKP1 header checksum or reserved bytes");

    const auto count = read_le<std::uint32_t>(h, 32);
    const auto size = read_le<std::uint64_t>(h, 40);
    require(count > 0 && count <= max_tensor_count && count <= limits.max_tensors,
            "Invalid or excessive tensor count");
    std::uint64_t cursor = sizeof(Header) + count * sizeof(Descriptor);
    require(size == static_cast<std::uint64_t>(end) && size >= cursor, "Bad CKP1 file size");
    std::vector<Descriptor> descriptors(count);
    auto index = std::as_writable_bytes(std::span(descriptors));
    read_exact(input, index);
    require(crc32c(index) == read_le<std::uint32_t>(h, 48), "Bad CKP1 descriptor checksum");

    Checkpoint result;
    result.metadata = {read_le<std::uint64_t>(h, 8), read_le<std::uint64_t>(h, 16),
                       std::bit_cast<double>(read_le<std::uint64_t>(h, 24))};
    result.tensors.resize(count);
    std::vector<std::string_view> names(count);
    std::uint64_t remaining = limits.max_snapshot_bytes;
    // Validate the entire layout before allocating any payload from the file.
    for (std::size_t i = 0; i < count; ++i) {
        auto& tensor = result.tensors[i];
        const auto& d = descriptors[i].data;
        const auto length = parse_tensor(d, tensor);
        names[i] = tensor.name;
        require(length <= remaining && length <= tensor.bytes.max_size(), "Excessive tensor size");
        remaining -= length;
        require(read_le<std::uint64_t>(d, 0) == cursor && length <= size - cursor,
                "Invalid tensor extent");
        cursor += length;
        const auto gap = padding(length);
        require(gap <= size - cursor, "Missing tensor padding");
        cursor += gap;
    }
    require(cursor == size && unique_names(names), "Trailing bytes or duplicate tensor name");

    std::array<std::byte, alignment> pad;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& d = descriptors[i].data;
        auto& bytes = result.tensors[i].bytes;
        bytes.resize(static_cast<std::size_t>(read_le<std::uint64_t>(d, 8)));
        read_exact(input, bytes);
        require(crc32c(bytes) == read_le<std::uint32_t>(d, 16), "Bad CKP1 tensor checksum");
        auto gap = std::span(pad).first(padding(bytes.size()));
        read_exact(input, gap);
        require(zeros(gap), "Bad CKP1 tensor padding");
    }
    return result;
}

Checkpoint CheckpointLoader::load_latest(const std::filesystem::path& directory, LoadLimits limits) {
    for (const auto& file : detail::candidates(directory)) {
        try {
            auto checkpoint = load(file.path, limits);
            if (checkpoint.metadata.step == file.step) return checkpoint;
        } catch (const std::runtime_error&) {
            // A damaged file or one pruned after enumeration cannot be used.
        }
    }
    throw std::runtime_error("No valid committed checkpoint in directory");
}

} // namespace ckpt
