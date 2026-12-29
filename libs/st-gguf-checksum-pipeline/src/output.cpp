#include "internal.hpp"
#include <algorithm>
#include <charconv>
#include <cstring>

namespace stgguf::detail {
namespace {
// Reuse the encoder for byte-for-byte header verification before resuming.
class Writer {
    File& file;
    Bytes buffer, scratch;
    std::size_t used = 0;
    std::uint64_t total = 0;
public:
    Writer(Workspace& work, File& dest, bool verify = false)
        : file(dest), buffer(work.writer), scratch(verify ? Bytes(work.arena) : Bytes{}) {}

    std::uint64_t flush() {
        auto pending = buffer.first(used);
        if (scratch.empty()) {
            file.write(pending);
        } else {
            file.read(scratch.first(used));
            if (!std::equal(pending.begin(), pending.end(), scratch.begin()))
                throw std::runtime_error("GGUF header mismatch");
        }
        total += used;
        used = 0;
        return total;
    }

    void put(Byte b) {
        if (used == buffer.size()) flush();
        buffer[used++] = b;
    }

    void u32(std::uint32_t n) {
        for (unsigned i = 0; i < 4; ++i) put(static_cast<Byte>(n >> (8 * i)));
    }

    void u64(std::uint64_t n) {
        u32(static_cast<std::uint32_t>(n));
        u32(static_cast<std::uint32_t>(n >> 32));
    }

    void raw(std::string_view text) {
        for (auto c : text) put(static_cast<Byte>(c));
    }

    void string(std::string_view text) {
        u64(text.size());
        raw(text);
    }

    void number(std::uint64_t n) {
        char digits[20];
        auto result = std::to_chars(digits, digits + sizeof(digits), n);
        raw({digits, static_cast<std::size_t>(result.ptr - digits)});
    }

    void json(std::string_view text) {
        put('"');
        for (char c : text) {
            auto b = static_cast<Byte>(c);
            if (b < 32) {
                constexpr char hex[] = "0123456789abcdef";
                raw("\\u00");
                put(static_cast<Byte>(hex[b / 16]));
                put(static_cast<Byte>(hex[b % 16]));
            } else {
                if (c == '"' || c == '\\') put('\\');
                put(b);
            }
        }
        put('"');
    }

    void digest(const Digest& hash) {
        auto hex = hex_digest(hash);
        json({hex.data(), hex.size()});
    }

    std::uint64_t finish_header() {
        while ((total + used) % alignment) put(0);
        return flush();
    }
};

std::uint32_t gguf_type(DType t) {
    switch (t) {
    case DType::f32: return 0;
    case DType::f16: return 1;
    case DType::q8_0: return 8;
    case DType::bf16: return 30;
    case DType::i8: case DType::u8: case DType::mxfp8: return 24;
    }
    throw std::logic_error("invalid GGUF dtype");
}
} // namespace

std::uint64_t gguf_header(Workspace& work, File& file, bool verify) {
    Writer w(work, file, verify);
    w.raw("GGUF");
    w.u32(3);
    w.u64(work.count);
    w.u64(5);

    constexpr auto string_type = 8u, array_type = 9u;
    w.string("general.architecture");
    w.u32(string_type);
    w.string("safetensors");
    w.string("general.alignment");
    w.u32(4);
    w.u32(alignment);
    for (const bool source : {true, false}) {
        w.string(source ? "st.source_dtype" : "st.encoding");
        w.u32(array_type);
        w.u32(string_type);
        w.u64(work.count);
        for (const auto& t : work.list()) w.string(name(source ? t.source : t.output));
    }
    w.string("st.source_rank");
    w.u32(array_type);
    w.u32(0); // UINT8
    w.u64(work.count);
    for (const auto& t : work.list()) w.put(t.rank);

    for (const auto& t : work.list()) {
        w.string(t.key());
        w.u32(t.rank ? t.rank : 1);
        w.u64(t.output == DType::mxfp8 ? t.inner() / 32 * 33 : t.inner());
        for (int i = t.rank - 2; i >= 0; --i) w.u64(t.shape[i]);
        w.u32(gguf_type(t.output));
        w.u64(t.output_offset);
    }
    return w.finish_header();
}

void ledger_row(Workspace& work, File& file, const Tensor& t, std::uint64_t base, const Hashes& hashes) {
    Writer w(work, file);
    w.raw("{\"name\":"); w.json(t.key());
    w.raw(",\"shard\":"); w.number(t.shard);
    w.raw(",\"source_dtype\":"); w.json(name(t.source));
    w.raw(",\"dtype\":"); w.json(name(t.output));
    w.raw(",\"shape\":[");
    for (unsigned i = 0; i < t.rank; ++i) {
        if (i) w.put(',');
        w.number(t.shape[i]);
    }
    w.raw("],\"source_offset\":"); w.number(t.input_offset);
    w.raw(",\"source_bytes\":"); w.number(t.source_size());
    w.raw(",\"output_offset\":"); w.number(base + t.output_offset);
    w.raw(",\"output_bytes\":"); w.number(t.output_size());
    w.raw(",\"source_sha256\":"); w.digest(hashes.source);
    w.raw(",\"output_sha256\":"); w.digest(hashes.output);
    w.raw("}\n");
    w.flush();
}
} // namespace stgguf::detail
