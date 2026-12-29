#include "nvme_telemetry/export.hpp"

#include <algorithm>
#include <bit>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace nvme_telemetry {
namespace {

constexpr auto magic = std::bit_cast<std::array<std::byte, 8>>(
    std::array{'N', 'V', 'M', 'T', 'R', 'A', 'C', 'E'});
constexpr std::uint16_t version = 1;
constexpr std::uint16_t header_size = 24;
constexpr std::uint32_t stride = 64;
constexpr std::size_t overhead = header_size + sizeof(std::uint32_t);

constexpr auto crc_table = [] {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < table.size(); ++i) {
        auto word = i;
        for (int bit = 0; bit < 8; ++bit) {
            word = (word >> 1) ^ ((word & 1) ? 0xedb88320u : 0u);
        }
        table[i] = word;
    }
    return table;
}();

std::uint32_t checksum(std::span<const std::byte> bytes) noexcept {
    std::uint32_t crc = 0xffffffffu;
    for (const auto byte : bytes) {
        const auto index = (crc ^ std::to_integer<unsigned>(byte)) & 255u;
        crc = (crc >> 8) ^ crc_table[index];
    }
    return ~crc;
}

template<class T>
using Octets = std::array<std::byte, sizeof(T)>;

template<class T>
constexpr void adjust_order(Octets<T>& bytes) noexcept {
    if constexpr (std::endian::native == std::endian::big) {
        std::reverse(bytes.begin(), bytes.end());
    }
}

template<class T>
void write_le(std::byte*& dst, T value) noexcept {
    auto bytes = std::bit_cast<Octets<T>>(value);
    adjust_order<T>(bytes);
    dst = std::copy(bytes.begin(), bytes.end(), dst);
}

template<class T>
T read_le(const std::byte*& src) noexcept {
    Octets<T> bytes;
    std::copy_n(src, sizeof(T), bytes.begin());
    src += sizeof(T);
    adjust_order<T>(bytes);
    return std::bit_cast<T>(bytes);
}

// Specify the byte layout independently of native structure packing.
template<class Record, class Visit>
void fields(Record& record, Visit visit) {
    visit(record.request_id);
    visit(record.enqueue_ns);
    visit(record.submit_ns);
    visit(record.first_subblock_done_ns);
    visit(record.last_subblock_done_ns);
    visit(record.h2d_ready_ns);
    visit(record.bytes);
    visit(record.subblocks);
    visit(record.lane);
    visit(record.layer);
    visit(record.flags);
}

std::streamsize stream_size(std::size_t n) {
    if (!std::in_range<std::streamsize>(n)) {
        throw std::length_error("trace exceeds stream size limit");
    }
    return static_cast<std::streamsize>(n);
}

} // namespace

TraceBytes dump_trace(std::span<const IoRequestRecord> records) {
    TraceBytes data;
    if (records.size() > (data.max_size() - overhead) / stride) {
        throw std::length_error("trace exceeds buffer size limit");
    }
    data.resize(overhead + stride * records.size());
    auto* cursor = std::copy(magic.begin(), magic.end(), data.data());
    write_le(cursor, version);
    write_le(cursor, header_size);
    write_le(cursor, stride);
    write_le(cursor, static_cast<std::uint64_t>(records.size()));
    for (const auto& record : records) {
        fields(record, [&](auto value) { write_le(cursor, value); });
    }
    write_le(cursor, checksum({data.data(), data.size() - sizeof(std::uint32_t)}));
    return data;
}

std::vector<IoRequestRecord> load_trace(std::span<const std::byte> data) {
    if (data.size() < overhead) throw std::invalid_argument("truncated trace");
    const auto* cursor = data.data() + magic.size();
    if (!std::equal(magic.begin(), magic.end(), data.begin()) ||
        read_le<std::uint16_t>(cursor) != version ||
        read_le<std::uint16_t>(cursor) != header_size || read_le<std::uint32_t>(cursor) != stride) {
        throw std::invalid_argument("unsupported trace header");
    }
    const auto count = read_le<std::uint64_t>(cursor);
    const auto payload_size = data.size() - overhead;
    if (payload_size % stride != 0 || payload_size / stride != count) {
        throw std::invalid_argument("invalid trace length");
    }
    const auto* trailer = cursor + payload_size;
    if (checksum(data.first(header_size + payload_size)) != read_le<std::uint32_t>(trailer)) {
        throw std::invalid_argument("trace checksum mismatch");
    }
    std::vector<IoRequestRecord> records(static_cast<std::size_t>(count));
    for (auto& record : records) {
        fields(record, [&]<class T>(T& value) { value = read_le<T>(cursor); });
    }
    return records;
}

void save_trace(const std::filesystem::path& path, std::span<const IoRequestRecord> records) {
    const auto data = dump_trace(records);
    const auto length = stream_size(data.size());
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(data.data()), length);
    file.close();
}

std::vector<IoRequestRecord> load_trace_file(const std::filesystem::path& path) {
    std::ifstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path, std::ios::binary | std::ios::ate);
    const std::streamoff end = file.tellg();
    if (!std::in_range<std::size_t>(end)) throw std::length_error("invalid trace file size");
    const auto size = static_cast<std::size_t>(end);
    const auto length = stream_size(size);
    file.seekg(0);
    TraceBytes data(size);
    if (length != 0) file.read(reinterpret_cast<char*>(data.data()), length);
    return load_trace(data);
}

} // namespace nvme_telemetry
