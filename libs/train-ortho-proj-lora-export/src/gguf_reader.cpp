#include "ortho_lora/gguf.hpp"
#include "wire.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <set>
#include <utility>

namespace ortho_lora {
namespace {
using namespace wire;

struct Reader {
    std::span<const std::byte> bytes;
    std::size_t pos = 0;

    std::size_t remaining() const { return bytes.size() - pos; }
    std::span<const std::byte> take(std::size_t n) {
        require(n <= remaining(), "truncated GGUF");
        const auto result = bytes.subspan(pos, n);
        pos += n;
        return result;
    }
    std::uint64_t integer(unsigned count) {
        const auto part = take(count);
        std::uint64_t result = 0;
        for (unsigned i = 0; i < count; ++i)
            result |= std::to_integer<std::uint64_t>(part[i]) << (8u * i);
        return result;
    }
    std::uint32_t u32() { return static_cast<std::uint32_t>(integer(4)); }
    std::size_t size() {
        const auto value = integer(8);
        require(std::in_range<std::size_t>(value), "GGUF length exceeds host capacity");
        return static_cast<std::size_t>(value);
    }
    std::string_view string() {
        const auto part = take(size());
        return {reinterpret_cast<const char*>(part.data()), part.size()};
    }

    // Unused metadata may have any of the v3 scalar, string or array types.
    void skip(std::uint32_t type, std::size_t count = 1, unsigned depth = 0) {
        require(depth <= 32, "GGUF metadata nesting is too deep");
        switch (type) {
            case 0: case 1: take(count); break;
            case 2: case 3: take(multiply(count, 2)); break;
            case 4: case 5: case 6: take(multiply(count, 4)); break;
            case 7:
                for (auto v : take(count)) require(v <= std::byte{1}, "invalid GGUF bool");
                break;
            case string_type:
                require(count <= remaining() / 8, "truncated GGUF string array");
                for (std::size_t i = 0; i < count; ++i) string();
                break;
            case array_type:
                require(count <= remaining() / 12, "truncated GGUF array");
                for (std::size_t i = 0; i < count; ++i) {
                    const auto element_type = u32();
                    const auto n = size();
                    skip(element_type, n, depth + 1);
                }
                break;
            case 10: case 11: case 12: take(multiply(count, 8)); break;
            default: throw std::invalid_argument("invalid GGUF metadata type");
        }
    }
};

struct Metadata {
    std::string_view architecture;
    float alpha = 0;
    std::uint32_t alignment = 32;
};

Metadata metadata(Reader& reader, std::size_t count) {
    Metadata meta;
    std::set<std::string_view> keys;
    require(count <= reader.remaining() / 14, "invalid GGUF metadata count");
    for (std::size_t i = 0; i < count; ++i) {
        const auto key = reader.string();
        check_text(key);
        require(key.size() <= 65535 && keys.insert(key).second, "invalid or duplicate GGUF key");
        const auto type = reader.u32();
        if (key == "general.architecture") {
            require(type == string_type, "invalid architecture type");
            meta.architecture = reader.string();
            check_text(meta.architecture);
        } else if (key == "general.type") {
            require(type == string_type && reader.string() == "adapter", "expected GGUF adapter");
        } else if (key == "adapter.type") {
            require(type == string_type && reader.string() == "lora", "expected LoRA adapter");
        } else if (key == "adapter.lora.alpha") {
            require(type == float_type, "expected float32 alpha");
            meta.alpha = std::bit_cast<float>(reader.u32());
            require(std::isfinite(meta.alpha), "invalid GGUF alpha");
        } else if (key == "general.alignment") {
            require(type == uint_type, "expected uint32 alignment");
            meta.alignment = reader.u32();
            check_alignment(meta.alignment);
        } else {
            reader.skip(type);
        }
    }
    for (auto key : {"general.architecture", "general.type", "adapter.type", "adapter.lora.alpha"})
        require(keys.contains(key), "missing required GGUF metadata");
    return meta;
}

struct Tensor {
    std::size_t cols = 0, rows = 0;
    Precision type{};
    std::size_t offset = 0, bytes = 0;
};

struct Pair {
    std::string_view name;
    Tensor a, b;
};

std::vector<Pair> descriptors(Reader& reader, std::size_t count, std::uint32_t alignment) {
    require(count && count % 2 == 0 && count <= reader.remaining() / 48, "invalid GGUF tensor count");
    std::map<std::string_view, std::size_t> indices;
    std::vector<Pair> pairs;
    std::vector<std::pair<std::size_t, std::size_t>> ranges;
    for (std::size_t i = 0; i < count; ++i) {
        const auto name = reader.string();
        check_name(name);
        const bool is_a = name.ends_with(suffix_a);
        require(is_a || name.ends_with(suffix_b), "expected LoRA tensor suffix");
        const auto base = name.substr(0, name.size() - suffix_a.size());
        const auto [it, fresh] = indices.emplace(base, pairs.size());
        if (fresh) pairs.push_back({base, {}, {}});
        auto& pair = pairs[it->second];
        Tensor& t = is_a ? pair.a : pair.b;
        require(!t.bytes && reader.u32() == 2, "duplicate tensor or invalid dimensionality");
        t.cols = reader.size();
        t.rows = reader.size();
        t.type = static_cast<Precision>(reader.u32());
        t.offset = reader.size();
        require(t.cols && t.rows && t.offset % alignment == 0, "invalid tensor shape or alignment");
        t.bytes = multiply(multiply(t.cols, t.rows), width(t.type));
        ranges.emplace_back(t.offset, add(t.offset, t.bytes));
    }
    for (const auto& pair : pairs)
        require(pair.a.bytes && pair.b.bytes && pair.a.rows == pair.b.cols,
                "missing LoRA factor or rank mismatch");

    // Offsets are relative to the aligned data section, independent of
    // descriptor order. Validate the whole layout before decoding values.
    const auto start = aligned(reader.pos, alignment);
    reader.take(start - reader.pos);
    std::sort(ranges.begin(), ranges.end());
    std::size_t end = 0;
    for (const auto& range : ranges) {
        require(range.first >= end && range.second <= reader.remaining(),
                "overlapping or out-of-bounds GGUF tensor");
        end = aligned(range.second, alignment);
    }
    require(end == reader.remaining(), "truncated padding or trailing GGUF bytes");
    return pairs;
}

std::vector<float> unpack(std::span<const std::byte> data, const Tensor& t) {
    Reader reader{data.subspan(t.offset, t.bytes)};
    std::vector<float> result(t.bytes / width(t.type));
    if (t.type == Precision::fp32 && std::endian::native == std::endian::little) {
        std::memcpy(result.data(), reader.bytes.data(), t.bytes);
    } else {
        for (float& v : result) {
            if (t.type == Precision::fp32) {
                v = std::bit_cast<float>(reader.u32());
            } else {
                const auto bits = static_cast<std::uint16_t>(reader.integer(2));
                v = t.type == Precision::fp16 ? detail::from_fp16(bits) : detail::from_bf16(bits);
            }
        }
    }
    for (float v : result) require(std::isfinite(v), "nonfinite GGUF factor");
    return result;
}
} // namespace

Adapter decode_gguf(std::span<const std::byte> bytes) {
    Reader reader{bytes};
    require(reader.u32() == magic && reader.u32() == version, "expected little-endian GGUF v3");
    const auto tensors = reader.size();
    const auto keys = reader.size();
    const auto meta = metadata(reader, keys);
    const auto pairs = descriptors(reader, tensors, meta.alignment);
    const auto data = bytes.subspan(reader.pos);
    Adapter adapter{std::string(meta.architecture), meta.alpha, {}};
    adapter.layers.reserve(pairs.size());
    for (const auto& [name, a, b] : pairs) {
        adapter.layers.push_back({std::string(name), {a.cols, b.rows, a.rows},
                                  unpack(data, a), unpack(data, b), a.type, b.type});
    }
    return adapter;
}
} // namespace ortho_lora
