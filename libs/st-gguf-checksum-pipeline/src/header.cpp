#include "internal.hpp"
#include <algorithm>
#include <cstring>
#include <numeric>

namespace stgguf::detail {
namespace {
[[noreturn]] void invalid() {
    throw std::invalid_argument("invalid Safetensors JSON header");
}

DType destination(DType type, Target target) {
    if (type != DType::f32 && type != DType::bf16) return type;
    switch (target) {
    case Target::preserve: return type;
    case Target::f16: return DType::f16;
    case Target::q8_0: return DType::q8_0;
    case Target::mxfp8: return DType::mxfp8;
    }
    throw std::invalid_argument("unsupported conversion");
}

// The cursor only moves forward. Decoding in place never overtakes unread input.
class Header {
    Byte* pos;
    Byte* end;

    Byte pop() {
        if (pos == end) invalid();
        return *pos++;
    }

    void space() {
        while (pos != end && (*pos == ' ' || *pos == '\n' || *pos == '\r' || *pos == '\t')) ++pos;
    }

    bool take(char c) {
        space();
        if (pos == end || *pos != c) return false;
        ++pos;
        return true;
    }

    void require(char c) {
        if (!take(c)) invalid();
    }

    unsigned unicode_unit() {
        unsigned value = 0;
        for (int i = 0; i < 4; ++i) {
            auto c = pop();
            value *= 16;
            if (c >= '0' && c <= '9') value += c - '0';
            else if (c >= 'a' && c <= 'f') value += c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') value += c - 'A' + 10;
            else invalid();
        }
        return value;
    }

    unsigned escaped() {
        const auto c = pop();
        switch (c) {
        case '"': case '\\': case '/': return c;
        case 'b': return 8;
        case 't': return 9;
        case 'n': return 10;
        case 'f': return 12;
        case 'r': return 13;
        case 'u': {
            auto cp = unicode_unit();
            if (cp >= 0xd800 && cp <= 0xdbff) {
                if (pop() != '\\' || pop() != 'u') invalid();
                const auto low = unicode_unit();
                if (low < 0xdc00 || low > 0xdfff) invalid();
                cp = 0x10000 + (cp - 0xd800) * 1024 + low - 0xdc00;
            }
            return cp;
        }
        default: invalid();
        }
    }

    unsigned utf8(unsigned lead) {
        if (lead < 0xc2 || lead > 0xf4) invalid();
        const unsigned count = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
        auto cp = lead & (0x3fU >> count);
        for (unsigned i = 0; i < count; ++i) {
            const auto c = pop();
            if ((c & 0xc0) != 0x80) invalid();
            cp = (cp << 6) | (c & 63);
        }
        if ((count == 2 && cp < 0x800) || (count == 3 && cp < 0x10000)) invalid();
        return cp;
    }

    std::string_view string() {
        require('"');
        auto* begin = pos;
        auto* out = pos;
        for (;;) {
            const auto c = pop();
            if (c == '"') break;
            if (c < 32) invalid();
            const auto cp = c == '\\' ? escaped() : c >= 128 ? utf8(c) : c;
            if (cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) invalid();
            if (cp < 128) {
                *out++ = static_cast<Byte>(cp);
            } else {
                const auto extra = cp < 0x800 ? 1 : cp < 0x10000 ? 2 : 3;
                const auto lead = extra == 1 ? 0xc0u : extra == 2 ? 0xe0u : 0xf0u;
                *out++ = static_cast<Byte>(lead | (cp >> (6 * extra)));
                for (int i = extra - 1; i >= 0; --i)
                    *out++ = static_cast<Byte>(0x80 | ((cp >> (6 * i)) & 63));
            }
        }
        return {reinterpret_cast<const char*>(begin), static_cast<std::size_t>(out - begin)};
    }

    std::uint64_t number() {
        space();
        auto digit = [&] { return pos != end && *pos >= '0' && *pos <= '9'; };
        if (!digit()) invalid();
        if (*pos == '0') {
            ++pos;
            if (digit()) invalid();
            return 0;
        }
        std::uint64_t value = 0;
        while (digit()) {
            const auto d = static_cast<unsigned>(pop() - '0');
            if (value > (max_position - d) / 10) invalid();
            value = 10 * value + d;
        }
        return value;
    }

    void metadata(Workspace& work) {
        require('{');
        if (take('}')) return;
        std::size_t n = 0;
        do {
            if (n == work.metadata.size()) throw std::length_error("too many metadata keys");
            work.metadata[n++] = string();
            require(':');
            string();
        } while (take(','));
        require('}');
        auto keys = std::span(work.metadata).first(n);
        std::sort(keys.begin(), keys.end());
        if (std::adjacent_find(keys.begin(), keys.end()) != keys.end()) invalid();
    }

    void shape(Tensor& tensor) {
        require('[');
        tensor.elements = 1;
        if (take(']')) return; // Represent a scalar as a one-element GGUF vector.
        do {
            auto n = number();
            if (!n || tensor.rank == 4) throw std::invalid_argument("unsupported tensor shape");
            if (tensor.elements > max_position / n) throw std::overflow_error("shape overflow");
            tensor.shape[tensor.rank++] = n;
            tensor.elements *= n;
        } while (take(','));
        require(']');
    }

    DType dtype() {
        const auto text = string();
        for (auto t : {DType::f32, DType::f16, DType::bf16, DType::i8, DType::u8})
            if (text == name(t)) return t;
        throw std::invalid_argument("unknown Safetensors dtype");
    }

    void descriptor(Tensor& t, std::uint64_t base, std::uint64_t size, Target target) {
        require('{');
        unsigned fields = 0;
        std::uint64_t start = 0, stop = 0;
        do {
            auto key = string();
            require(':');
            if (key == "dtype" && !(fields & 1)) {
                fields |= 1;
                t.source = dtype();
            } else if (key == "shape" && !(fields & 2)) {
                fields |= 2;
                shape(t);
            } else if (key == "data_offsets" && !(fields & 4)) {
                fields |= 4;
                require('[');
                start = number();
                require(',');
                stop = number();
                require(']');
            } else invalid();
        } while (take(','));
        require('}');
        if (fields != 7 || stop < start || stop > size - base || stop - start != t.source_size())
            throw std::invalid_argument("invalid tensor size or offsets");
        t.input_offset = base + start;
        t.output = destination(t.source, target);
        if ((t.output == DType::q8_0 || t.output == DType::mxfp8) && t.inner() % 32)
            throw std::invalid_argument("quantized rows must be a multiple of 32 elements");
    }

public:
    explicit Header(Bytes data) : pos(data.data()), end(pos + data.size()) {}

    void parse(Workspace& work, std::uint32_t shard, std::uint64_t base, Target target) {
        if (pop() != '{') invalid();
        bool has_metadata = false;
        const auto first = work.count;
        const auto size = work.stamps[shard].size;
        if (!take('}')) {
            do {
                auto key = string();
                require(':');
                if (key == "__metadata__") {
                    if (has_metadata) invalid();
                    metadata(work);
                    has_metadata = true;
                    continue;
                }
                if (work.count == max_tensors) throw std::length_error("too many tensors");
                auto& t = work.tensors[work.count++];
                t = {};
                if (key.empty() || key.size() > sizeof(t.label) || key.find('\0') != key.npos)
                    throw std::invalid_argument("invalid tensor name");
                std::memcpy(t.label, key.data(), key.size());
                t.length = static_cast<Byte>(key.size());
                t.shard = shard;
                descriptor(t, base, size, target);
            } while (take(','));
            require('}');
        }
        space();
        if (pos != end) invalid();
        auto tensors = work.list().subspan(first);
        std::sort(tensors.begin(), tensors.end(), [](const Tensor& a, const Tensor& b) {
            return a.input_offset < b.input_offset;
        });
        auto next = base;
        for (auto& t : tensors) {
            if (t.input_offset != next) throw std::invalid_argument("overlapping or gapped data");
            next += t.source_size();
            t.output_offset = work.payload_end;
            work.payload_end = aligned(add(work.payload_end, t.output_size()));
        }
        if (next != size) throw std::invalid_argument("unindexed tensor data");
    }
};

void hash_number(Sha256& hash, std::uint64_t value) {
    std::array<Byte, 8> data;
    for (unsigned i = 0; i < 8; ++i) data[i] = static_cast<Byte>(value >> (8 * i));
    hash.update(data);
}
} // namespace

Digest plan(Workspace& work, std::span<const fs::path> paths, Target target) {
    Sha256 hash;
    hash.update(bytes("stgguf-plan-v1"));
    hash_number(hash, static_cast<unsigned>(target));
    hash_number(hash, paths.size());
    for (std::uint32_t i = 0; i < paths.size(); ++i) {
        const auto& path = paths[i];
        const auto info = work.stamps[i] = stamp(path);
        const auto path_bytes = path.native().size() * sizeof(fs::path::value_type);
        hash_number(hash, path_bytes);
        hash.update({reinterpret_cast<const Byte*>(path.c_str()), path_bytes});
        hash_number(hash, info.size);
        hash_number(hash, static_cast<std::uint64_t>(info.modified.time_since_epoch().count()));

        File file(path, Mode::read);
        std::array<Byte, 8> prefix;
        file.read(prefix);
        hash.update(prefix);
        std::uint64_t length = 0;
        for (unsigned j = 0; j < 8; ++j) length |= std::uint64_t{prefix[j]} << (8 * j);
        if (!length || length > max_header_bytes || length > info.size - 8)
            throw std::length_error("invalid Safetensors header length");
        auto header = Bytes(work.arena).first(static_cast<std::size_t>(length));
        file.read(header);
        hash.update(header);
        Header(header).parse(work, i, length + 8, target);
    }
    if (!work.count) throw std::invalid_argument("archive contains no tensors");
    auto order = std::span(work.order).first(work.count);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](auto a, auto b) {
        return work.tensors[a].key() < work.tensors[b].key();
    });
    for (std::size_t i = 1; i < order.size(); ++i)
        if (work.tensors[order[i - 1]].key() == work.tensors[order[i]].key())
            throw std::invalid_argument("duplicate tensor name");
    return hash.digest();
}
} // namespace stgguf::detail
