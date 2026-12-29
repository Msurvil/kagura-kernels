#include "internal.hpp"

#include <algorithm>

namespace mxpack::detail {
namespace {

// GGUF v3 value types and ggml's signed byte tensor type.
constexpr u32 uint_type = 4, string_type = 8, array_type = 9, i8_tensor = 24;
constexpr u64 kv_count = 12;
constexpr std::string_view pack_name = "Microscaling block pack";

struct Encoder {
    std::vector<std::byte>& data;
    void raw(View bytes) {
        require(bytes.size() <= max_header - data.size(), "GGUF header exceeds 64 MiB");
        data.insert(data.end(), bytes.begin(), bytes.end());
    }
    template<class T> void number(T n) {
        std::array<std::byte, sizeof(T)> bytes;
        encode(bytes.data(), n);
        raw(bytes);
    }
    void text(std::string_view s) {
        number(u64(s.size()));
        raw(as_view(s));
    }
    void key(std::string_view k, u32 type) {
        text(k);
        number(type);
    }
    void array(std::string_view k, u32 type, u64 count) {
        key(k, array_type);
        number(type);
        number(count);
    }
};

struct Decoder {
    std::istream& f;
    u64 pos = 0;
    void read(Bytes bytes) {
        pos = add(pos, bytes.size());
        require(pos <= max_header, "GGUF header too long");
        read_all(f, bytes);
    }
    template<class T> T number() {
        std::array<std::byte, sizeof(T)> bytes;
        read(bytes);
        return decode<T>(bytes.data());
    }
    std::string text() {
        auto n = number<u64>();
        require(n && n <= max_name, "bad GGUF string length");
        std::string result(n, '\0');
        read(std::as_writable_bytes(std::span(result)));
        return result;
    }
    void key(std::string_view name, u32 type) {
        require(text() == name && number<u32>() == type, "unexpected GGUF metadata key or type");
    }
    void array(std::string_view name, u32 type, u64 count) {
        key(name, array_type);
        require(number<u32>() == type && number<u64>() == count, "bad GGUF array");
    }
};

void check_zero(std::istream& f, u64 n) {
    if (!n) return;
    std::array<std::byte, sector> buf;
    require(n < sector, "invalid padding length");
    read_all(f, Bytes(buf).first(n));
    require(std::all_of(buf.begin(), buf.begin() + n, [](std::byte b) { return b == std::byte{}; }),
            "nonzero GGUF padding");
}

} // namespace

Header make_header(Plan& plan) {
    Header h{};
    Encoder out{h.bytes};
    const auto count = u64(plan.entries.size());
    out.raw(as_view("GGUF"));
    out.number(u32{3});
    out.number(count);
    out.number(kv_count);
    out.key("general.architecture", string_type);
    out.text("mxpack");
    out.key("general.name", string_type);
    out.text(pack_name);
    out.key("general.alignment", uint_type);
    out.number(u32{sector});
    out.key("mxpack.version", uint_type);
    out.number(u32{1});
    auto strings = [&](std::string_view key, std::string Source::*member) {
        out.array(key, string_type, count);
        for (const auto& e : plan.entries) out.text(plan.sources[e.source].*member);
    };
    strings("mxpack.weights", &Source::name);
    strings("mxpack.dtypes", &Source::dtype);
    strings("mxpack.shapes", &Source::shape);
    auto ids = [&](std::string_view key, u32 Entry::*member) {
        out.array(key, uint_type, count);
        for (const auto& e : plan.entries) out.number(e.*member);
    };
    ids("mxpack.layers", &Entry::layer);
    ids("mxpack.experts", &Entry::expert);
    ids("mxpack.widths", &Entry::width);
    out.array("mxpack.crc32c", uint_type, count);
    h.checksums = h.bytes.size();
    for (u64 i = 0; i < count; ++i) out.number(u32{0});
    out.key("mxpack.header_crc32c", uint_type);
    h.header_crc = h.bytes.size();
    out.number(u32{0});
    for (std::size_t i = 0; i < count; ++i) {
        const Entry& e = plan.entries[i];
        out.text("mx." + std::to_string(i));
        out.number(u32{1});
        out.number(e.size());
        out.number(i8_tensor);
        out.number(e.offset);
    }
    plan.data_start = aligned(h.bytes.size());
    h.bytes.resize(plan.data_start);
    const auto& last = plan.entries.back();
    require(add(plan.data_start, add(last.offset, aligned(last.size()))) <= max_offset,
            "GGUF exceeds file offset limit");
    return h;
}

void Header::finish(std::span<const u32> crcs) {
    for (std::size_t i = 0; i < crcs.size(); ++i)
        encode(bytes.data() + checksums + i * 4, crcs[i]);
    encode(bytes.data() + header_crc, u32{0});
    encode(bytes.data() + header_crc, crc32c(bytes));
}

void check_payload(std::istream& f, u64 size, u32 expected, Bytes scratch) {
    Crc crc;
    for (u64 left = size; left;) {
        auto chunk = scratch.first(std::min<u64>(left, scratch.size()));
        read_all(f, chunk);
        crc.update(chunk);
        left -= chunk.size();
    }
    require(crc.value() == expected, "payload CRC32C mismatch");
    check_zero(f, aligned(size) - size);
}

// Parse the on-disk directory independently. Never use an unchecked file length
// to allocate memory, and require all offsets to follow the preceding extent.
std::size_t verify_gguf(const fs::path& path, std::size_t scratch_size) {
    require(scratch_size > 0 && scratch_size <= verify_buffer, "invalid verification buffer");
    auto length = file_bytes(path);
    std::ifstream f(path, std::ios::binary);
    Decoder in{f};
    require(in.number<u32>() == 0x46554747 && in.number<u32>() == 3, "expected GGUF v3");
    auto count = in.number<u64>();
    require(count && count <= max_entries && in.number<u64>() == kv_count, "invalid GGUF counts");
    in.key("general.architecture", string_type);
    require(in.text() == "mxpack", "unsupported GGUF architecture");
    in.key("general.name", string_type);
    require(in.text() == pack_name, "unexpected GGUF name");
    in.key("general.alignment", uint_type);
    require(in.number<u32>() == sector, "invalid GGUF alignment");
    in.key("mxpack.version", uint_type);
    require(in.number<u32>() == 1, "unknown mxpack version");
    for (auto k : {"mxpack.weights", "mxpack.dtypes", "mxpack.shapes"}) {
        in.array(k, string_type, count);
        for (u64 i = 0; i < count; ++i) in.text();
    }
    for (auto k : {"mxpack.layers", "mxpack.experts"}) {
        in.array(k, uint_type, count);
        for (u64 i = 0; i < count; ++i) in.number<u32>();
    }
    struct Item { u32 width, crc; u64 size; };
    std::vector<Item> items(count);
    in.array("mxpack.widths", uint_type, count);
    for (auto& item : items) {
        item.width = in.number<u32>();
        require(item.width == 16 || item.width == 32, "invalid MX block width");
    }
    in.array("mxpack.crc32c", uint_type, count);
    for (auto& item : items) item.crc = in.number<u32>();
    in.key("mxpack.header_crc32c", uint_type);
    auto crc_position = in.pos;
    auto expected = in.number<u32>();
    u64 offset = 0;
    for (std::size_t i = 0; i < count; ++i) {
        require(in.text() == "mx." + std::to_string(i) && in.number<u32>() == 1,
                "invalid tensor name or rank");
        auto& item = items[i];
        item.size = in.number<u64>();
        require(item.size && item.size % (item.width + 1) == 0 && in.number<u32>() == i8_tensor,
                "invalid GGUF tensor size or type");
        require(in.number<u64>() == offset, "invalid GGUF tensor offset");
        offset = add(offset, aligned(item.size));
    }
    auto start = aligned(in.pos);
    require(add(start, offset) == length, "GGUF length mismatch");
    check_zero(f, start - in.pos);
    seek_read(f, 0);
    std::vector<std::byte> scratch(scratch_size);
    Crc crc;
    for (u64 pos = 0; pos < start;) {
        auto chunk = Bytes(scratch).first(std::min<u64>(start - pos, scratch.size()));
        read_all(f, chunk);
        auto stop = pos + chunk.size();
        for (auto i = std::max(pos, crc_position); i < std::min(stop, crc_position + 4); ++i)
            chunk[i - pos] = std::byte{};
        crc.update(chunk);
        pos = stop;
    }
    require(crc.value() == expected, "GGUF header CRC32C mismatch");
    for (const auto& item : items) check_payload(f, item.size, item.crc, scratch);
    return count;
}

} // namespace mxpack::detail

namespace mxpack {
std::size_t verify(const std::filesystem::path& path) {
    return detail::verify_gguf(path, detail::verify_buffer);
}
} // namespace mxpack
