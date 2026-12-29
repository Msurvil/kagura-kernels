#include "checked.hpp"

#include <functional>

namespace gguf {
namespace {

struct Name {
    std::size_t hash;
    Region bytes;
};

struct Range {
    std::uint64_t begin, end;
};

struct Entry {
    Name name;
    Range payload;
};

Name reference(std::uint64_t start, std::string_view name) {
    return {std::hash<std::string_view>{}(name), {start + 8, name.size()}};
}

// Hash matches are only candidates. Compare the original name bytes to decide.
void check_names(const Input& input, Name a, Name b) {
    if (a.bytes.size != b.bytes.size) return;
    std::array<std::byte, 256> left, right;
    for (std::uint64_t i = 0; i < a.bytes.size; i += left.size()) {
        const auto n = static_cast<std::size_t>(std::min<std::uint64_t>(left.size(), a.bytes.size - i));
        input.read_at(a.bytes.offset + i, std::span(left).first(n));
        input.read_at(b.bytes.offset + i, std::span(right).first(n));
        if (!std::equal(left.begin(), left.begin() + n, right.begin())) return;
    }
    throw Error("duplicate GGUF key or tensor name");
}

// Index one bounded batch at a time. A larger table trades extra scans for a
// fixed memory ceiling, including when offsets are in arbitrary physical order.
template<class Next>
void validate_table(const Input& input, std::endian order, Decoder& cursor,
                    std::uint64_t count, Next next) {
    constexpr std::size_t capacity = 4096;
    std::array<Name, capacity> names;
    std::array<Range, capacity> ranges;
    const auto by_hash = [](Name a, Name b) { return a.hash < b.hash; };
    const auto by_start = [](Range a, Range b) { return a.begin < b.begin; };
    while (count) {
        const auto n = static_cast<std::size_t>(std::min<std::uint64_t>(count, capacity));
        for (std::size_t i = 0; i < n; ++i) {
            const auto entry = next(cursor);
            names[i] = entry.name;
            ranges[i] = entry.payload;
        }
        count -= n;
        const auto name_end = names.begin() + n;
        std::sort(names.begin(), name_end, by_hash);
        for (auto it = names.begin(); it != name_end; ++it) {
            for (auto other = it + 1; other != name_end && other->hash == it->hash; ++other)
                check_names(input, *it, *other);
        }
        const bool tensors = ranges[0].end != 0;
        const auto range_end = ranges.begin() + n;
        if (tensors) {
            std::sort(ranges.begin(), range_end, by_start);
            for (std::size_t i = 1; i < n; ++i) {
                if (ranges[i].begin < ranges[i - 1].end) throw Error("overlapping tensor data");
            }
        }
        if (!count) break;
        Decoder rest(input, order, cursor.position());
        for (std::uint64_t i = 0; i < count; ++i) {
            const auto entry = next(rest);
            auto it = std::lower_bound(names.begin(), name_end, entry.name, by_hash);
            for (; it != name_end && it->hash == entry.name.hash; ++it)
                check_names(input, *it, entry.name);
            if (tensors) {
                const auto at = std::lower_bound(ranges.begin(), range_end, entry.payload, by_start);
                if ((at != range_end && at->begin < entry.payload.end) ||
                    (at != ranges.begin() && (at - 1)->end > entry.payload.begin))
                    throw Error("overlapping tensor data");
            }
        }
    }
}

} // namespace

Header inspect(const Input& input) {
    Header h;
    h.file_size = input.size();
    if (h.file_size < 24) throw Error("truncated GGUF header");
    std::array<char, 8> prefix;
    input.read_at(0, std::as_writable_bytes(std::span(prefix)));
    if (std::string_view(prefix.data(), 4) != "GGUF") throw Error("bad GGUF magic");
    const std::string_view version(prefix.data() + 4, 4);
    if (version == std::string_view("\0\0\0\3", 4))
        h.order = std::endian::big;
    else if (version != std::string_view("\3\0\0\0", 4))
        throw Error("expected GGUF version 3");

    Decoder cursor(input, h.order, 8);
    h.tensor_count = cursor.scalar<std::uint64_t>();
    h.metadata_count = cursor.scalar<std::uint64_t>();
    if (h.metadata_count > cursor.remaining() / 14 || h.tensor_count > cursor.remaining() / 33)
        throw Error("impossible GGUF counts");

    std::array<char, max_key_bytes> key;
    validate_table(input, h.order, cursor, h.metadata_count, [&](Decoder& d) -> Entry {
        const auto start = d.position();
        const auto field = d.metadata(key);
        if (field.key == "general.alignment") {
            if (field.type != Type::u32) throw Error("general.alignment must be uint32");
            h.alignment_value = field.value.offset;
            h.alignment = Decoder(input, h.order, field.value).scalar<std::uint32_t>();
            aligned(0, h.alignment);
        }
        return {reference(start, field.key), {}};
    });

    h.tensor_table = cursor.position();
    std::uint64_t furthest = 0;
    validate_table(input, h.order, cursor, h.tensor_count, [&](Decoder& d) -> Entry {
        const auto start = d.position();
        const auto info = d.tensor();
        if (info.offset % h.alignment) throw Error("unaligned tensor offset");
        const auto end = detail::add(info.offset, info.payload_bytes());
        furthest = std::max(furthest, end);
        return {reference(start, info.name()), {info.offset, end}};
    });
    h.table_end = cursor.position();
    h.data_offset = aligned(h.table_end, h.alignment);
    if (h.tensor_count && detail::add(h.data_offset, furthest) > h.file_size)
        throw Error("truncated tensor data");
    return h;
}

} // namespace gguf
