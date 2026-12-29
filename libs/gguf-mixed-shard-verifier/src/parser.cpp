#include "gsv/verifier.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <fstream>
#include <limits>
#include <set>
#include <utility>

namespace gsv {
namespace {

using U64 = std::uint64_t;
constexpr U64 max_entries = 1u << 20;
constexpr auto max_shards = std::numeric_limits<std::uint16_t>::max();

class Reader {
public:
    explicit Reader(const std::filesystem::path& path) : file_(path, std::ios::binary | std::ios::ate) {
        const std::streamoff end = file_.tellg();
        if (end < 0 || !file_.seekg(0)) {
            throw Error(Code::io, "cannot open or measure shard");
        }
        size = static_cast<U64>(end);
    }

    U64 size{};
    U64 pos{};
    bool big_endian{};

    void require(U64 count) const {
        if (count > size - pos) {
            throw Error(Code::truncated, "read past file at byte " + std::to_string(pos));
        }
    }

    void read(char* dst, std::size_t count) {
        require(count);
        if (!file_.read(dst, static_cast<std::streamsize>(count))) {
            throw Error(Code::io, "failed reading metadata");
        }
        pos += count;
    }

    void skip(U64 count) {
        require(count);
        if (count <= 256) {
            char bytes[256];
            read(bytes, static_cast<std::size_t>(count));
        } else {
            pos += count;
            if (!file_.seekg(static_cast<std::streamoff>(pos))) {
                throw Error(Code::io, "failed seeking through metadata");
            }
        }
    }

    template<class T>
    T number() {
        std::array<char, sizeof(T)> b;
        read(b.data(), b.size());
        if (big_endian != (std::endian::native == std::endian::big)) {
            std::reverse(b.begin(), b.end());
        }
        return std::bit_cast<T>(b);
    }

    std::uint32_t u32() { return number<std::uint32_t>(); }
    U64 u64() { return number<U64>(); }

    std::string identifier(U64 maximum) {
        const auto n = u64();
        if (!n || n > maximum) {
            throw Error(Code::schema, "invalid identifier length");
        }
        require(n);
        std::string s(static_cast<std::size_t>(n), '\0');
        read(s.data(), s.size());
        for (unsigned char c : s) {
            if (c < 33 || c > 126) {
                throw Error(Code::schema, "invalid identifier character");
            }
        }
        return s;
    }

private:
    std::ifstream file_;
};

enum Tag : std::uint32_t {
    u8, i8, u16, i16, u32, i32, f32, boolean, string, array, u64, i64, f64
};

void consume(Reader& r, std::uint32_t tag, U64 count, unsigned depth) {
    constexpr unsigned widths[]{1, 1, 2, 2, 4, 4, 4, 1, 8, 12, 8, 8, 8};
    if (tag > f64) {
        throw Error(Code::schema, "unknown metadata type");
    }
    if (depth > 16) {
        throw Error(Code::limit, "metadata nesting exceeds 16 levels");
    }
    // For variable-width values, check space for at least the length/type fields.
    if (count > (r.size - r.pos) / widths[tag]) {
        throw Error(Code::truncated, "metadata count exceeds remaining file");
    }
    if (tag == array) {
        for (U64 i = 0; i < count; ++i) {
            const auto element = r.u32();
            const auto length = r.u64();
            consume(r, element, length, depth + 1);
        }
    } else if (tag == string) {
        for (U64 i = 0; i < count; ++i) {
            r.skip(r.u64());
        }
    } else if (tag == boolean) {
        std::array<char, 4096> values;
        while (count) {
            const auto n = static_cast<std::size_t>(std::min<U64>(values.size(), count));
            r.read(values.data(), n);
            for (std::size_t i = 0; i < n; ++i) {
                if (values[i] != 0 && values[i] != 1) {
                    throw Error(Code::schema, "invalid boolean");
                }
            }
            count -= n;
        }
    } else {
        r.skip(count * widths[tag]);
    }
}

struct Metadata {
    std::optional<std::uint16_t> index, count;
    std::optional<std::int32_t> total;
    std::uint32_t alignment = 32;
    std::string architecture;
    std::map<std::string, std::uint32_t> topology;
};

Metadata metadata(Reader& r, U64 entries) {
    Metadata m;
    std::set<std::string> seen;
    U64 key_bytes = 0;
    for (U64 i = 0; i < entries; ++i) {
        const auto key = r.identifier(65535);
        key_bytes += key.size();
        if (key_bytes > (64u << 20)) {
            throw Error(Code::limit, "metadata key budget exceeded");
        }
        if (!seen.insert(key).second) {
            throw Error(Code::duplicate, "repeated key " + key);
        }
        const auto tag = r.u32();
        const auto expect = [&](Tag wanted) {
            if (tag != wanted) {
                throw Error(Code::schema, "wrong metadata type for " + key);
            }
        };
        if (key == "split.no") {
            expect(u16);
            m.index = r.number<std::uint16_t>();
        } else if (key == "split.count") {
            expect(u16);
            m.count = r.number<std::uint16_t>();
        } else if (key == "split.tensors.count") {
            expect(i32);
            m.total = r.number<std::int32_t>();
        } else if (key == "general.alignment") {
            expect(u32);
            m.alignment = r.u32();
            if (!m.alignment || m.alignment % 8) {
                throw Error(Code::alignment, "expected a positive multiple of 8 for alignment");
            }
        } else if (key == "general.architecture") {
            expect(string);
            m.architecture = r.identifier(65535);
        } else if (key.ends_with(".block_count") || key.ends_with(".expert_count") ||
                   key.ends_with(".expert_used_count") || key.ends_with(".embedding_length")) {
            expect(u32);
            m.topology.emplace(key, r.u32());
        } else {
            if (key == "general.file_type" || key == "general.quantization_version") {
                expect(u32);
            }
            if (key == "general.name" || key == "general.description" || key == "general.type") {
                expect(string);
            }
            consume(r, tag, 1, 0);
        }
    }
    if (m.count || m.index || m.total) {
        if (!m.count || !m.index || !m.total || *m.count == 0 || *m.index >= *m.count || *m.total < 0) {
            throw Error(Code::split, "incomplete or invalid split metadata");
        }
    }
    return m;
}

Tensor read_tensor(Reader& r) {
    Tensor t;
    t.name = r.identifier(64);
    const auto rank = r.u32();
    if (!rank || rank > 4) {
        throw Error(Code::shape, "invalid rank for " + t.name);
    }
    for (std::uint32_t i = 0; i < rank; ++i) {
        t.dimensions.push_back(r.u64());
    }
    t.type = r.u32();
    t.offset = r.u64();
    t.bytes = tensor_bytes(t.type, t.dimensions);
    return t;
}

void validate_extents(Shard& shard, Options options) {
    std::sort(shard.tensors.begin(), shard.tensors.end(),
              [](const Tensor& a, const Tensor& b) { return a.offset < b.offset; });
    U64 end = 0;
    const auto available = shard.file_bytes - shard.data_offset;
    for (const auto& t : shard.tensors) {
        if (t.offset % shard.alignment) {
            throw Error(Code::alignment, "unaligned offset for " + t.name);
        }
        if (t.offset > available || t.bytes > available - t.offset) {
            throw Error(Code::truncated, "extent outside file for " + t.name);
        }
        if (options.strict_sectors && (shard.data_offset + t.offset) % 4096) {
            throw Error(Code::sector, "physical start outside 4096-byte boundary for " + t.name);
        }
        if (t.offset < end) {
            throw Error(Code::overlap, "overlapping tensor " + t.name);
        }
        end = t.offset + t.bytes;
    }
}

struct Part {
    Shard shard;
    Metadata meta;
    bool big_endian;
};

Part read_shard(const std::filesystem::path& file, Options options, U64 budget) {
    Reader r(file);
    if (r.u32() != 0x46554747u) {
        throw Error(Code::magic, "expected GGUF signature");
    }
    const auto version = r.u32();
    if (version == 0x03000000u) {
        r.big_endian = true;
    } else if (version != 3) {
        throw Error(Code::version, "expected version 3");
    }
    const auto tensors = r.u64();
    const auto entries = r.u64();
    if (tensors > budget || entries > max_entries) {
        throw Error(Code::limit, "entry count exceeds budget");
    }
    auto m = metadata(r, entries);
    Shard shard;
    shard.path = file;
    shard.index = m.index.value_or(0);
    shard.alignment = m.alignment;
    shard.file_bytes = r.size;
    for (U64 i = 0; i < tensors; ++i) {
        shard.tensors.push_back(read_tensor(r));
    }
    const auto padding = (m.alignment - r.pos % m.alignment) % m.alignment;
    r.require(padding);
    shard.data_offset = r.pos + padding;
    validate_extents(shard, options);
    return {std::move(shard), std::move(m), r.big_endian};
}

void merge_topology(Archive& archive, const Metadata& m) {
    if (!m.architecture.empty()) {
        if (!archive.architecture.empty() && m.architecture != archive.architecture) {
            throw Error(Code::topology, "inconsistent shard architecture");
        }
        archive.architecture = m.architecture;
    }
    for (const auto& [key, value] : m.topology) {
        const auto [it, added] = archive.topology.emplace(key, value);
        if (!added && it->second != value) {
            throw Error(Code::topology, "inconsistent shard metadata for " + key);
        }
    }
}

std::uint32_t index_of(std::string_view field, std::uint32_t limit) {
    std::uint32_t value{};
    const auto end = field.data() + field.size();
    const auto [ptr, error] = std::from_chars(field.data(), end, value);
    if (error != std::errc{} || ptr != end || value >= limit ||
        (field.size() > 1 && field.front() == '0')) {
        throw Error(Code::topology, "invalid layer or expert index " + std::string(field));
    }
    return value;
}

std::size_t expert_field(std::string_view name) {
    for (std::string_view marker : {".expert.", ".experts.", ".ffn_up.", ".ffn_down.", ".ffn_gate."}) {
        const auto pos = name.find(marker);
        if (pos == name.npos) {
            continue;
        }
        const auto start = pos + marker.size();
        // A normal dense projection such as ffn_up.weight has no index.
        if (marker.starts_with(".expert") ||
            (start < name.size() && name[start] >= '0' && name[start] <= '9')) {
            return start;
        }
    }
    return name.npos;
}

// Only impose numbering rules when the corresponding architecture field is declared.
void check_indices(const Archive& archive) {
    const auto field = [&](const char* suffix) -> std::optional<std::uint32_t> {
        const auto it = archive.topology.find(archive.architecture + suffix);
        if (it == archive.topology.end()) {
            return std::nullopt;
        }
        return it->second;
    };
    const auto blocks = field(".block_count"), experts = field(".expert_count");
    const auto used = field(".expert_used_count");
    if (used && experts && *used > *experts) {
        throw Error(Code::topology, "active experts exceed expert count");
    }
    std::set<std::uint32_t> layers;
    std::map<std::string, std::size_t> families;
    for (const auto& shard : archive.shards) {
        for (const auto& t : shard.tensors) {
            const std::string_view name(t.name);
            if (blocks && name.starts_with("blk.")) {
                const auto end = name.find('.', 4);
                layers.insert(index_of(name.substr(4, end - 4), *blocks));
            }
            if (!experts) {
                continue;
            }
            const auto start = expert_field(name);
            if (start != name.npos) {
                const auto end = name.find('.', start);
                index_of(name.substr(start, end - start), *experts);
                // Canonical indices and global name uniqueness make a count sufficient.
                ++families[t.name.substr(0, start) + (end == name.npos ? "" : t.name.substr(end))];
            }
            if (name.ends_with("_exps.weight") &&
                (t.dimensions.size() < 3 || t.dimensions[2] != *experts)) {
                throw Error(Code::topology, "packed expert count differs for " + t.name);
            }
        }
    }
    if (blocks && !layers.empty() && layers.size() != *blocks) {
        throw Error(Code::missing, "missing indexed layer");
    }
    for (const auto& [family, count] : families) {
        if (count != *experts) {
            throw Error(Code::missing, "incomplete expert group " + family);
        }
    }
}

} // namespace

Archive inspect(std::span<const std::filesystem::path> files, Options options) {
    if (files.empty() || files.size() > max_shards) {
        throw Error(Code::split, "expected 1 to 65535 shards");
    }
    Archive archive;
    std::optional<std::int32_t> total;
    bool big_endian = false;
    U64 count = 0;
    std::set<std::uint16_t> indices;
    std::set<std::string> names;
    for (const auto& file : files) {
        try {
            auto [shard, m, order] = read_shard(file, options, max_entries - count);
            if (m.count.value_or(1) != files.size()) {
                throw Error(Code::split, "supplied files differ from declared shard count");
            }
            if (archive.shards.empty()) {
                total = m.total;
                big_endian = order;
            } else if (total != m.total || big_endian != order) {
                throw Error(Code::split, "inconsistent tensor totals or byte order");
            }
            if (!indices.insert(shard.index).second) {
                throw Error(Code::split, "duplicate shard index " + std::to_string(shard.index));
            }
            merge_topology(archive, m);
            for (const auto& t : shard.tensors) {
                if (!names.insert(t.name).second) {
                    throw Error(Code::duplicate, "duplicate tensor " + t.name);
                }
            }
            count += shard.tensors.size();
            archive.shards.push_back(std::move(shard));
        } catch (const Error& e) {
            throw Error(e.code(), file.string() + ": " + e.what());
        }
    }
    if (total && count != static_cast<U64>(*total)) {
        throw Error(Code::missing, "actual tensor count differs from split.tensors.count");
    }
    std::sort(archive.shards.begin(), archive.shards.end(),
              [](const Shard& a, const Shard& b) { return a.index < b.index; });
    check_indices(archive);
    return archive;
}

Archive inspect(const std::filesystem::path& path, Options options) {
    std::vector<std::filesystem::path> files;
    try {
        if (std::filesystem::is_directory(path)) {
            for (const auto& entry : std::filesystem::directory_iterator(path)) {
                if (entry.path().extension() == ".gguf" && entry.is_regular_file()) {
                    if (files.size() == max_shards) {
                        throw Error(Code::limit, "too many shards");
                    }
                    files.push_back(entry.path());
                }
            }
        } else {
            files.push_back(path);
        }
    } catch (const std::filesystem::filesystem_error& e) {
        throw Error(Code::io, e.what());
    }
    return inspect(files, options);
}

} // namespace gsv
