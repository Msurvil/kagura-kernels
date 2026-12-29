#include "detail.hpp"

#include <algorithm>
#include <tuple>

namespace ggdiff::detail {

void Header::read(char* dest, u64 n) {
    if (n > remaining() || !file.read(dest, static_cast<std::streamsize>(n)))
        invalid("truncated header");
    pos += n;
}

void Header::skip(u64 n) {
    if (n > remaining()) invalid("invalid metadata length");
    pos += n;
    if (n && !file.seekg(static_cast<std::streamoff>(pos))) invalid("metadata seek failed");
}

std::uint32_t Header::uint32() {
    unsigned char x[4];
    read(reinterpret_cast<char*>(x), sizeof(x));
    return std::uint32_t{x[0]} | (std::uint32_t{x[1]} << 8)
         | (std::uint32_t{x[2]} << 16) | (std::uint32_t{x[3]} << 24);
}

u64 Header::uint64() {
    const auto low = uint32();
    return low | (u64{uint32()} << 32);
}

void measure(Tensor& t) {
    const auto& fmt = layout(t.dtype);
    t.elements = 1;
    if (std::find(t.shape.begin(), t.shape.end(), 0) != t.shape.end())
        t.elements = 0;
    else
        for (auto dim : t.shape) t.elements = product(t.elements, dim);
    if (fmt.block != 1 && (t.shape.empty() || t.shape.back() % fmt.block != 0))
        invalid("incomplete quantization block in row");
    t.bytes = product(t.elements / fmt.block, fmt.bytes);
}

void validate_utf8(std::string_view s) {
    for (std::size_t i = 0; i < s.size();) {
        const auto first = static_cast<unsigned char>(s[i++]);
        if (first < 128) continue;
        if (first < 0xc2 || first > 0xf4) invalid("invalid UTF-8");
        const unsigned count = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
        unsigned cp = first & (0x3fu >> count);
        for (unsigned j = 0; j < count; ++j) {
            if (i == s.size() || (s[i] & 0xc0) != 0x80) invalid("invalid UTF-8");
            cp = (cp << 6) | (s[i++] & 0x3f);
        }
        if ((count == 2 && cp < 0x800) || (count == 3 && cp < 0x10000) ||
            cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) invalid("invalid UTF-8");
    }
}

} // namespace ggdiff::detail

namespace ggdiff {

Archive::Archive(const std::filesystem::path& path)
    : stream_(path, std::ios::binary | std::ios::ate) {
    using namespace detail;
    const std::streamoff end = stream_.tellg();
    if (end < 0 || !stream_.seekg(0)) invalid("cannot open archive");
    size_ = static_cast<u64>(end);
    Header h(stream_, size_);
    const bool gguf = h.uint32() == 0x46554747;
    stream_.seekg(0);
    h.pos = 0;
    format_ = gguf ? Format::GGUF : Format::Safetensors;
    const u64 base = gguf ? parse_gguf(h, tensors_) : parse_safetensors(h, tensors_);
    next_ = h.pos;

    std::sort(tensors_.begin(), tensors_.end(), [](const auto& x, const auto& y) {
        return std::tie(x.offset, x.bytes) < std::tie(y.offset, y.bytes);
    });
    u64 cursor = 0;
    for (auto& t : tensors_) {
        if (t.offset < cursor || (!gguf && t.offset != cursor))
            invalid("overlap or gap in tensor data");
        if (base > size_ || t.offset > size_ - base || t.bytes > size_ - base - t.offset)
            invalid("tensor outside archive");
        cursor = t.offset + t.bytes;
        t.offset += base;
    }
    if (!gguf && cursor != size_ - base) invalid("unclaimed tensor data");
    std::sort(tensors_.begin(), tensors_.end(), [](const auto& x, const auto& y) {
        return x.name < y.name;
    });
    for (std::size_t i = 1; i < tensors_.size(); ++i)
        if (tensors_[i - 1].name == tensors_[i].name) invalid("duplicate tensor name");
}

void Archive::read_at(std::uint64_t position, std::span<std::uint8_t> dest) {
    if (position > size_ || dest.size() > size_ - position)
        detail::invalid("read outside archive");
    if (dest.empty()) return;
    if ((position != next_ && !stream_.seekg(static_cast<std::streamoff>(position))) ||
        !stream_.read(reinterpret_cast<char*>(dest.data()),
                      static_cast<std::streamsize>(dest.size())))
        detail::invalid("tensor read failed");
    next_ = position + dest.size();
}

} // namespace ggdiff
