// SPDX-License-Identifier: MIT
#include <gguf/index.hpp>

#include "checked.hpp"

#include <iterator>
#include <new>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace gguf {

BlockLayout block_layout(GgmlType type) noexcept {
    using enum GgmlType;
    switch (type) {
    case I8:      return {1, 1};
    case F16: case BF16: case I16: return {1, 2};
    case F32: case I32: return {1, 4};
    case F64: case I64: return {1, 8};
    case Q4_0: case IQ4_NL: return {32, 18};
    case Q4_1:    return {32, 20};
    case Q5_0:    return {32, 22};
    case Q5_1:    return {32, 24};
    case Q8_0:    return {32, 34};
    case Q8_1:    return {32, 36};
    case Q2_K:    return {256, 84};
    case Q3_K:    return {256, 110};
    case Q4_K:    return {256, 144};
    case Q5_K:    return {256, 176};
    case Q6_K:    return {256, 210};
    case Q8_K:    return {256, 292};
    case IQ2_XXS: return {256, 66};
    case IQ2_XS:  return {256, 74};
    case IQ3_XXS: return {256, 98};
    case IQ1_S:   return {256, 50};
    case IQ3_S:   return {256, 110};
    case IQ2_S:   return {256, 82};
    case IQ4_XS:  return {256, 136};
    case IQ1_M:   return {256, 56};
    case TQ1_0:   return {256, 54};
    case TQ2_0:   return {256, 66};
    case MXFP4:   return {32, 17};
    case NVFP4:   return {64, 36};
    }
    return {};
}

namespace detail {

constexpr std::size_t scalar_sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

class Reader {
public:
    Reader(std::span<const std::byte> bytes, Limits limits,
           std::endian order = std::endian::little) noexcept
        : bytes_(bytes), limits_(limits), order_(order) {}

    Result<Index> parse(u64 file_size) {
        Index index;
        if (!directory(index, file_size)) return {{}, error_};
        return {std::move(index), {}};
    }

    bool value(ValueType type, Value& result, std::uint32_t depth = 0) noexcept {
        const auto start = pos_;
        if (type == ValueType::string) {
            std::string_view ignored;
            if (!string(ignored)) return false;
        } else if (type == ValueType::array) {
            if (depth >= limits_.max_array_depth || depth >= Limits::hard_depth)
                return fail(ErrorCode::limit_exceeded, pos_, "array nesting limit");
            ValueType element{};
            u64 count{};
            if (!tag(element) || !read(count)) return false;
            if (count > limits_.max_array_elements)
                return fail(ErrorCode::limit_exceeded, pos_ - 8, "array element budget");
            limits_.max_array_elements -= count;
            if (element == ValueType::array || element == ValueType::string) {
                // Even empty strings and arrays require a length or an array header.
                const auto minimum = element == ValueType::array ? 12u : 8u;
                if (count > remaining() / minimum)
                    return fail(ErrorCode::truncated, pos_, "missing array elements");
                Value ignored;
                for (u64 i = 0; i < count; ++i)
                    if (!value(element, ignored, depth + 1)) return false;
            } else if (!scalars(element, count)) return false;
        } else if (!scalars(type, 1)) return false;
        result.type_ = type;
        result.bytes_ = bytes_.subspan(start, pos_ - start);
        result.order_ = order_;
        return true;
    }

private:
    std::span<const std::byte> bytes_;
    Limits limits_;
    std::endian order_;
    std::size_t pos_{};
    Error error_{};

    std::size_t remaining() const noexcept { return bytes_.size() - pos_; }

    bool fail(ErrorCode code, u64 offset, std::string_view message) noexcept {
        error_ = {code, offset, message};
        return false;
    }

    bool advance(u64 length) noexcept {
        if (length > remaining())
            return fail(ErrorCode::truncated, pos_, "incomplete field");
        pos_ += static_cast<std::size_t>(length);
        return true;
    }

    template<class T> bool read(T& out) noexcept {
        const auto start = pos_;
        if (!advance(sizeof(T))) return false;
        out = load<T>(bytes_.data() + start, order_);
        return true;
    }

    bool tag(ValueType& type) noexcept {
        std::uint32_t id{};
        if (!read(id)) return false;
        if (id >= std::size(scalar_sizes))
            return fail(ErrorCode::invalid_type, pos_ - 4, "unknown metadata type");
        type = static_cast<ValueType>(id);
        return true;
    }

    bool string(std::string_view& out, u64 name_limit = 0) noexcept {
        u64 length{};
        if (!read(length)) return false;
        if (name_limit && (!length || length > name_limit))
            return fail(ErrorCode::invalid_value, pos_ - 8, "invalid key or name length");
        const auto start = pos_;
        if (!advance(length)) return false;
        out = {reinterpret_cast<const char*>(bytes_.data() + start), pos_ - start};
        return true;
    }

    bool scalars(ValueType type, u64 count) noexcept {
        u64 length{};
        if (!multiply(count, scalar_sizes[static_cast<std::size_t>(type)], length))
            return fail(ErrorCode::overflow, pos_, "array byte length overflow");
        const auto start = pos_;
        if (!advance(length)) return false;
        if (type == ValueType::boolean) {
            for (auto i = start; i < pos_; ++i)
                if (bytes_[i] > std::byte{1})
                    return fail(ErrorCode::invalid_value, i, "boolean must be zero or one");
        }
        return true;
    }

    bool metadata(Index& index, u64 count) {
        // Even the shortest entry takes 8 + 1 + 4 + 1 bytes. A short prefix
        // should not trigger a large allocation solely from an untrusted count.
        const auto capacity = (std::min)({count, u64{4096}, u64{remaining() / 14}});
        index.metadata_.reserve(static_cast<std::size_t>(capacity));
        for (u64 i = 0; i < count; ++i) {
            Metadata entry;
            entry.info_offset = pos_;
            ValueType type{};
            if (!string(entry.key, 65535) || !tag(type)) return false;
            const auto payload = pos_;
            if (!value(type, entry.value)) return false;
            if (entry.key == "general.alignment") {
                const auto alignment = entry.value.as<std::uint32_t>();
                if (!alignment || !std::has_single_bit(*alignment))
                    return fail(ErrorCode::invalid_alignment, payload,
                                "general.alignment must be a uint32 power of two");
                index.alignment_ = *alignment;
            }
            index.metadata_.push_back(entry);
        }
        return names(index.metadata_, index.by_key_, &Metadata::key, ErrorCode::duplicate_key);
    }

    bool tensor(Tensor& t, std::uint32_t alignment) noexcept {
        t.info_offset = pos_;
        if (!string(t.name, 64) || !read(t.n_dims)) return false;
        if (!t.n_dims || t.n_dims > t.dims.size())
            return fail(ErrorCode::invalid_dimensions, pos_ - 4, "rank must be 1 to 4");
        u64 elements = 1;
        for (std::uint32_t i = 0; i < t.n_dims; ++i) {
            if (!read(t.dims[i])) return false;
            if (!t.dims[i])
                return fail(ErrorCode::invalid_dimensions, pos_ - 8, "zero dimension");
            if (!multiply(elements, t.dims[i], elements))
                return fail(ErrorCode::overflow, pos_ - 8, "dimension product overflow");
        }
        std::uint32_t id{};
        if (!read(id)) return false;
        t.type = static_cast<GgmlType>(id);
        const auto layout = block_layout(t.type);
        if (!layout.elements)
            return fail(ErrorCode::invalid_type, pos_ - 4, "unsupported GGML type");
        if (t.dims[0] % layout.elements)
            return fail(ErrorCode::invalid_dimensions, pos_ - 4, "incomplete row block");
        if (!multiply(elements / layout.elements, layout.bytes, t.byte_size))
            return fail(ErrorCode::overflow, pos_ - 4, "tensor byte size overflow");
        if (!read(t.offset)) return false;
        if (t.offset % alignment)
            return fail(ErrorCode::misaligned_tensor, pos_ - 8, "unaligned tensor offset");
        return true;
    }

    template<class Entry>
    bool names(const std::vector<Entry>& entries, std::vector<std::size_t>& ids,
               std::string_view Entry::*field, ErrorCode duplicate) {
        ids.resize(entries.size());
        std::iota(ids.begin(), ids.end(), std::size_t{0});
        const auto less = [&](auto a, auto b) { return entries[a].*field < entries[b].*field; };
        if (!std::is_sorted(ids.begin(), ids.end(), less))
            std::sort(ids.begin(), ids.end(), less);
        for (std::size_t i = 1; i < ids.size(); ++i) {
            const auto& a = entries[ids[i - 1]];
            const auto& b = entries[ids[i]];
            if (a.*field == b.*field)
                return fail(duplicate, (std::max)(a.info_offset, b.info_offset), "duplicate name");
        }
        return true;
    }

    bool ranges(Index& index, u64 file_size) {
        if (!round_up(pos_, index.alignment_, index.data_offset_))
            return fail(ErrorCode::overflow, pos_, "data alignment overflow");
        auto& tensors = index.tensors_;
        bool ordered = true;
        u64 previous_end = 0;
        for (auto& t : tensors) {
            const auto offset_field = t.info_offset + 16 + t.name.size() + 8 * t.n_dims;
            u64 end{};
            if (!add(index.data_offset_, t.offset, t.file_offset) ||
                !add(t.file_offset, t.byte_size, end))
                return fail(ErrorCode::overflow, offset_field, "tensor range overflow");
            if (end > file_size)
                return fail(ErrorCode::out_of_range, offset_field, "tensor extends past EOF");
            if (t.file_offset < previous_end) ordered = false;
            previous_end = end;
        }
        if (ordered) return true;

        // Arbitrary directory order is legal. Sort only when the linear check fails.
        auto ids = index.by_name_;
        std::sort(ids.begin(), ids.end(), [&](auto a, auto b) {
            return tensors[a].offset < tensors[b].offset;
        });
        for (std::size_t i = 1; i < ids.size(); ++i) {
            const auto& a = tensors[ids[i - 1]];
            const auto& b = tensors[ids[i]];
            if (b.offset - a.offset < a.byte_size)
                return fail(ErrorCode::overlapping_tensors, b.info_offset, "overlapping tensors");
        }
        return true;
    }

    bool directory(Index& index, u64 file_size) {
        if (file_size < bytes_.size())
            return fail(ErrorCode::out_of_range, file_size, "prefix exceeds file size");
        if (!advance(4)) return false;
        const bool reversed = std::memcmp(bytes_.data(), "FUGG", 4) == 0;
        if (!reversed && std::memcmp(bytes_.data(), "GGUF", 4) != 0)
            return fail(ErrorCode::bad_magic, 0, "expected GGUF magic");
        std::uint32_t version{};
        if (!read(version)) return false;
        if (version == 0x03000000u) order_ = std::endian::big;
        else if (version != 3 || reversed)
            return fail(ErrorCode::unsupported_version, 4, "expected GGUF version 3");
        index.order_ = order_;
        u64 tensors{}, keys{};
        if (!read(tensors) || !read(keys)) return false;
        if (tensors > limits_.max_tensors)
            return fail(ErrorCode::limit_exceeded, 8, "tensor count limit");
        if (keys > limits_.max_metadata)
            return fail(ErrorCode::limit_exceeded, 16, "metadata count limit");
        if (!metadata(index, keys)) return false;
        // A one-character tensor with one dimension takes at least 33 bytes.
        const auto capacity = (std::min)({tensors, u64{16384}, u64{remaining() / 33}});
        index.tensors_.reserve(static_cast<std::size_t>(capacity));
        for (u64 i = 0; i < tensors; ++i) {
            Tensor t;
            if (!tensor(t, index.alignment_)) return false;
            index.tensors_.push_back(t);
        }
        return names(index.tensors_, index.by_name_, &Tensor::name, ErrorCode::duplicate_tensor)
            && ranges(index, file_size);
    }
};

template<class Entry>
const Entry* lookup(const std::vector<Entry>& entries, const std::vector<std::size_t>& ids,
                    std::string_view Entry::*field, std::string_view name) noexcept {
    const auto it = std::lower_bound(ids.begin(), ids.end(), name,
        [&](auto i, auto key) { return entries[i].*field < key; });
    return it != ids.end() && entries[*it].*field == name ? &entries[*it] : nullptr;
}
} // namespace detail

std::optional<ArrayView> Value::array() const noexcept {
    if (type_ != ValueType::array) return std::nullopt;
    ArrayView view;
    const auto tag = detail::load<std::uint32_t>(bytes_.data(), order_);
    if (tag >= std::size(detail::scalar_sizes)) return std::nullopt;
    view.type_ = static_cast<ValueType>(tag);
    view.count_ = detail::load<std::uint64_t>(bytes_.data() + 4, order_);
    view.tail_ = bytes_.subspan(12);
    view.order_ = order_;
    return view;
}

std::optional<Value> ArrayView::next() noexcept {
    if (!count_) return std::nullopt;
    Limits limits;
    limits.max_array_depth = Limits::hard_depth;
    limits.max_array_elements = detail::max_u64;
    detail::Reader reader(tail_, limits, order_);
    Value element;
    if (!reader.value(type_, element)) return std::nullopt;
    tail_ = tail_.subspan(element.bytes().size());
    --count_;
    return element;
}

const Tensor* Index::find_tensor(std::string_view name) const noexcept {
    return detail::lookup(tensors_, by_name_, &Tensor::name, name);
}

const Value* Index::find_metadata(std::string_view key) const noexcept {
    const auto* entry = detail::lookup(metadata_, by_key_, &Metadata::key, key);
    return entry ? &entry->value : nullptr;
}

Result<Index> parse_directory(std::span<const std::byte> prefix, std::uint64_t file_size,
                              Limits limits) noexcept {
    try {
        return detail::Reader(prefix, limits).parse(file_size);
    } catch (const std::bad_alloc&) {
        return {{}, {ErrorCode::allocation_failed, 0, "index allocation failed"}};
    } catch (const std::length_error&) {
        return {{}, {ErrorCode::limit_exceeded, 0, "index exceeds container capacity"}};
    }
}

Result<Index> parse(std::span<const std::byte> file, Limits limits) noexcept {
    return parse_directory(file, file.size(), limits);
}

} // namespace gguf
