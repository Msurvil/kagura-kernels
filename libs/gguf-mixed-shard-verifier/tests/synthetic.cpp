#include "synthetic.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>

namespace fixture {
namespace {

U64 aligned(U64 n, unsigned alignment) {
    return n + (alignment - n % alignment) % alignment;
}

void payload(std::ostream& out, U64 size, U64 seed) {
    std::array<char, 32768> buffer;
    while (size) {
        const auto n = static_cast<std::size_t>(std::min<U64>(buffer.size(), size));
        for (std::size_t i = 0; i < n; ++i) {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            buffer[i] = static_cast<char>(seed & 255);
        }
        out.write(buffer.data(), static_cast<std::streamsize>(n));
        size -= n;
    }
}

} // namespace

TempDir::TempDir() {
    const auto base = std::filesystem::temp_directory_path();
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    for (unsigned i = 0; i < 1024; ++i) {
        path = base / ("gsv-" + std::to_string(now) + "-" + std::to_string(i));
        if (std::filesystem::create_directory(path)) {
            return;
        }
    }
    throw std::runtime_error("no available temporary directory");
}

TempDir::~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
}

void Header::put(U64 n, unsigned width) {
    for (unsigned i = 0; i < width; ++i) {
        const unsigned shift = (big ? width - i - 1 : i) * 8;
        bytes.push_back(static_cast<char>((n >> shift) & 255));
    }
}

void Header::str(std::string_view value) {
    put(value.size(), 8);
    bytes.append(value);
}

void Header::key(std::string_view name, unsigned tag) {
    ++entries;
    str(name);
    put(tag);
}

void Header::integer(std::string_view name, U64 value, unsigned tag, unsigned width) {
    key(name, tag);
    put(value, width);
}

void Header::text(std::string_view name, std::string_view value) {
    key(name, 8);
    str(value);
}

void Header::split(U64 index, U64 count, U64 total) {
    integer("split.no", index, 2, 2);
    integer("split.count", count, 2, 2);
    integer("split.tensors.count", total, 5);
}

File generate(const Path& path, const std::vector<Spec>& tensors, Header metadata, unsigned alignment) {
    if (alignment != 32) {
        metadata.integer("general.alignment", alignment);
    }
    Header header;
    header.big = metadata.big;
    header.bytes = "GGUF";
    header.put(3);
    header.put(tensors.size(), 8);
    header.put(metadata.entries, 8);
    header.bytes += metadata.bytes;

    File file;
    file.path = path;
    U64 pos = 0;
    for (const auto& t : tensors) {
        header.str(t.name);
        header.put(t.dimensions.size());
        for (auto dim : t.dimensions) {
            header.put(dim, 8);
        }
        header.put(t.type);
        file.offset_fields.push_back(header.bytes.size());
        header.put(pos, 8);
        file.starts.push_back(pos);
        pos = aligned(pos + gsv::tensor_bytes(t.type, t.dimensions), alignment);
    }
    file.data_start = aligned(header.bytes.size(), alignment);
    header.bytes.resize(static_cast<std::size_t>(file.data_start), '\0');
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write(header.bytes.data(), static_cast<std::streamsize>(header.bytes.size()));
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        file.starts[i] += file.data_start;
        out.seekp(static_cast<std::streamoff>(file.starts[i]));
        fixture::payload(out, gsv::tensor_bytes(t.type, t.dimensions), 17 + i * 719 + t.type);
    }
    out.close();
    return file;
}

std::vector<File> make_set(const Path& dir, unsigned shards, bool alternate,
                           unsigned layers, U64 columns, U64 rows) {
    std::filesystem::create_directories(dir);
    constexpr unsigned experts = 4;
    constexpr std::uint32_t types[][experts]{{1, 2, 8, 12}, {14, 30, 3, 7}};
    std::vector<std::vector<Spec>> parts(shards);
    for (unsigned layer = 0; layer < layers; ++layer) {
        for (unsigned e = 0; e < experts; ++e) {
            const auto index = (layer * experts + e) % shards;
            const auto name = "blk." + std::to_string(layer) + ".expert." + std::to_string(e) + ".up.weight";
            parts[index].push_back({name, {columns, rows}, types[alternate ? 1 : 0][e]});
        }
    }
    std::vector<File> files;
    for (unsigned i = 0; i < shards; ++i) {
        Header metadata;
        metadata.split(i, shards, layers * experts);
        if (i == 0) {
            metadata.text("general.architecture", "example");
            metadata.integer("example.block_count", layers);
            metadata.integer("example.expert_count", experts);
        }
        const auto path = dir / ("part-" + std::to_string(shards - i) + ".gguf");
        files.push_back(fixture::generate(path, parts[i], metadata, 4096));
    }
    return files;
}

void patch(const Path& path, U64 pos, U64 value, unsigned width) {
    Header bytes;
    bytes.put(value, width);
    std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.seekp(static_cast<std::streamoff>(pos));
    file.write(bytes.bytes.data(), width);
    file.close();
}

void flip(const Path& path, U64 pos) {
    std::ifstream input(path, std::ios::binary);
    input.exceptions(std::ios::badbit | std::ios::failbit | std::ios::eofbit);
    input.seekg(static_cast<std::streamoff>(pos));
    const auto value = input.get();
    input.close();
    fixture::patch(path, pos, static_cast<unsigned>(value) ^ 1u, 1);
}

void inject(const std::vector<File>& files, Fault fault) {
    const auto& file = files.at(1);
    switch (fault) {
    case Fault::overlap:
        fixture::patch(file.path, file.offset_fields.at(1), 0, 8);
        break;
    case Fault::misalignment:
        fixture::patch(file.path, file.offset_fields.at(0), 1, 8);
        break;
    case Fault::truncation:
        std::filesystem::resize_file(file.path, std::filesystem::file_size(file.path) - 1);
        break;
    case Fault::payload_flip:
        fixture::flip(file.path, file.starts.at(0) + 1);
        break;
    case Fault::missing_shard:
        std::filesystem::remove(file.path);
        break;
    }
}

} // namespace fixture
