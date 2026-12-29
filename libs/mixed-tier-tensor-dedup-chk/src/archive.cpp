#include "dedup_chk/archive.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <stdexcept>
#include <utility>

namespace dedup_chk {
namespace {

using U64 = std::uint64_t;
using U32 = std::uint32_t;

U64 checked_product(U64 a, U64 b) {
    if (b != 0 && a > std::numeric_limits<U64>::max() / b) {
        throw std::runtime_error("dimension or byte count overflow");
    }
    return a * b;
}

class Cursor {
public:
    explicit Cursor(Archive& input) : input_(input) {}
    U64 position() const noexcept { return position_; }
    U64 remaining() const noexcept { return input_.file_size() - position_; }

    void skip(U64 n) {
        if (n > remaining()) {
            throw std::runtime_error("truncated archive index");
        }
        position_ += n;
    }

    template<class T>
    T number() {
        std::array<std::byte, sizeof(T)> data;
        input_.read_at(position_, data);
        position_ += data.size();
        T result = 0;
        for (std::size_t i = 0; i < data.size(); ++i) {
            result |= std::to_integer<T>(data[i]) << (8 * i);
        }
        return result;
    }

    std::string name() {
        const U64 length = number<U64>();
        if (length == 0 || length > 65535 || length > remaining() || length > name_budget_) {
            throw std::runtime_error("invalid name length or archive name budget exceeded");
        }
        name_budget_ -= length;
        std::string result(static_cast<std::size_t>(length), '\0');
        input_.read_at(position_, std::as_writable_bytes(std::span(result)));
        position_ += length;
        return result;
    }

private:
    Archive& input_;
    U64 position_ = 0;
    U64 name_budget_ = 64 * 1024 * 1024;
};

void skip_values(Cursor& in, U32 type, U64 count) {
    // GGUF scalar widths in bytes. Strings and arrays carry additional lengths.
    constexpr std::array<U32, 13> widths{1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type == 8) {
        if (count > in.remaining() / 8) {
            throw std::runtime_error("truncated string array");
        }
        for (U64 i = 0; i < count; ++i) {
            in.skip(in.number<U64>());
        }
    } else if (type >= widths.size() || widths[type] == 0) {
        throw std::runtime_error("unsupported GGUF metadata type");
    } else {
        in.skip(checked_product(count, widths[type]));
    }
}

U32 read_metadata(Cursor& in) {
    const auto count = in.number<U64>();
    if (count > 1'000'000 || count > in.remaining() / 14) {
        throw std::runtime_error("invalid GGUF metadata count");
    }
    U32 alignment = 32;
    bool specified = false;
    for (U64 i = 0; i < count; ++i) {
        const auto key = in.name();
        const auto type = in.number<U32>();
        if (key == "general.alignment") {
            if (specified || type != 4) {
                throw std::runtime_error("duplicate or mistyped GGUF alignment");
            }
            specified = true;
            alignment = in.number<U32>();
            if (!std::has_single_bit(alignment)) {
                throw std::runtime_error("invalid GGUF alignment");
            }
        } else if (type == 9) {
            const auto element_type = in.number<U32>();
            const auto elements = in.number<U64>();
            skip_values(in, element_type, elements);
        } else {
            skip_values(in, type, 1);
        }
    }
    return alignment;
}

struct Layout {
    U32 elements;
    U32 bytes;
};

Layout gguf_layout(U32 dtype) {
    switch (dtype) {
    case 0: return {1, 4};    // F32
    case 1: return {1, 2};    // F16
    case 2: return {32, 18};  // Q4_0
    case 3: return {32, 20};  // Q4_1
    case 6: return {32, 22};  // Q5_0
    case 7: return {32, 24};  // Q5_1
    case 8: return {32, 34};  // Q8_0
    case 9: return {32, 36};  // Q8_1
    case 10: return {256, 84};  // Q2_K
    case 11: return {256, 110}; // Q3_K
    case 12: return {256, 144}; // Q4_K
    case 13: return {256, 176}; // Q5_K
    case 14: return {256, 210}; // Q6_K
    case 15: return {256, 292}; // Q8_K
    case 24: return {1, 1};   // I8
    case 25: return {1, 2};   // I16
    case 26: return {1, 4};   // I32
    case 27: return {1, 8};   // I64
    case 28: return {1, 8};   // F64
    case 30: return {1, 2};   // BF16
    default: throw std::runtime_error("unsupported GGUF tensor dtype");
    }
}

Tensor descriptor(Cursor& in, bool gguf) {
    Tensor t{};
    t.name = in.name();
    const auto rank = in.number<U32>();
    if ((gguf && (rank == 0 || rank > 4)) || rank > 8) {
        throw std::runtime_error("invalid tensor rank");
    }
    t.shape.reserve(rank);
    U64 elements = 1;
    for (U32 i = 0; i < rank; ++i) {
        const auto dimension = in.number<U64>();
        if (gguf && dimension == 0) {
            throw std::runtime_error("zero GGUF dimension");
        }
        elements = checked_product(elements, dimension);
        t.shape.push_back(dimension);
    }
    t.dtype = in.number<U32>();
    t.offset = in.number<U64>();
    if (gguf) {
        const auto layout = gguf_layout(t.dtype);
        if (t.shape.front() % layout.elements != 0) {
            throw std::runtime_error("GGUF row has a partial quantization block");
        }
        t.byte_length = checked_product(elements / layout.elements, layout.bytes);
    } else {
        t.byte_length = in.number<U64>();
        if ((elements == 0) != (t.byte_length == 0)) {
            throw std::runtime_error("manifest shape and payload disagree on emptiness");
        }
    }
    return t;
}

void read_index(Archive& archive, std::vector<Tensor>& tensors) {
    Cursor in(archive);
    const auto magic = in.number<U32>();
    const auto version = in.number<U32>();
    const bool gguf = magic == 0x46554747; // GGUF
    if ((!gguf && magic != 0x464d4454) || version != (gguf ? 3u : 1u)) { // TDMF
        throw std::runtime_error("expected GGUF v3 or TDMF v1");
    }
    const auto count = in.number<U64>();
    const auto alignment = gguf ? read_metadata(in) : 1u;
    // The shortest record has a one-byte name and 32 bytes of fields.
    if (count > 1'000'000 || count > in.remaining() / 33) {
        throw std::runtime_error("invalid tensor count");
    }
    for (U64 i = 0; i < count; ++i) {
        tensors.push_back(descriptor(in, gguf));
    }
    if (tensors.empty()) {
        return;
    }
    if (gguf) {
        in.skip((alignment - in.position() % alignment) % alignment);
    }
    const auto data_start = in.position();
    std::sort(tensors.begin(), tensors.end(), [](const Tensor& a, const Tensor& b) {
        return a.offset < b.offset;
    });
    U64 end = data_start;
    for (auto& t : tensors) {
        if (gguf) {
            if (t.offset % alignment != 0 || t.offset > in.remaining()) {
                throw std::runtime_error("misaligned or out-of-range GGUF offset");
            }
            t.offset += data_start;
        }
        if (t.offset < data_start || t.offset > archive.file_size()
            || t.byte_length > archive.file_size() - t.offset) {
            throw std::runtime_error("invalid extent or truncated payload at offset "
                                     + std::to_string(t.offset));
        }
        if (t.byte_length != 0) {
            if (t.offset < end) {
                throw std::runtime_error("overlapping tensor payloads");
            }
            end = t.offset + t.byte_length;
        }
    }
    std::sort(tensors.begin(), tensors.end(), [](const Tensor& a, const Tensor& b) {
        return a.name < b.name;
    });
    for (std::size_t i = 1; i < tensors.size(); ++i) {
        if (tensors[i - 1].name == tensors[i].name) {
            throw std::runtime_error("duplicate tensor name");
        }
    }
}

} // namespace

Archive::Archive(const std::filesystem::path& path)
    : stream_(path, std::ios::binary | std::ios::ate) {
    const std::streamoff length = stream_.tellg();
    if (length < 0) {
        throw std::runtime_error("cannot open or size archive");
    }
    next_ = size_ = static_cast<U64>(length);
    read_index(*this, tensors_);
}

void Archive::read_at(U64 offset, std::span<std::byte> destination) {
    if (offset > size_ || destination.size() > size_ - offset
        || destination.size() > static_cast<U64>(std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("read beyond end of archive");
    }
    if (destination.empty()) {
        return;
    }
    if (next_ != offset) {
        stream_.seekg(static_cast<std::streamoff>(offset));
    }
    if (!stream_.read(reinterpret_cast<char*>(destination.data()),
                      static_cast<std::streamsize>(destination.size()))) {
        throw std::runtime_error("short archive read or I/O error");
    }
    next_ = offset + destination.size();
}

} // namespace dedup_chk
