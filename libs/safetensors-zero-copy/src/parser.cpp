// SPDX-License-Identifier: MIT
#include <safetensors/safetensors.hpp>

#include "json.hpp"

#include <algorithm>
#include <iterator>
#include <limits>
#include <utility>

namespace safetensors {
namespace {
struct TypeInfo {
    std::string_view name;
    std::uint64_t size;
};
constexpr TypeInfo types[] = {
    {"BOOL", 1}, {"U8", 1}, {"I8", 1}, {"F8_E4M3", 1}, {"F8_E5M2", 1},
    {"I16", 2}, {"U16", 2}, {"F16", 2}, {"BF16", 2},
    {"I32", 4}, {"U32", 4}, {"F32", 4}, {"I64", 8}, {"U64", 8}, {"F64", 8}
};
static_assert(std::size(types) == static_cast<std::size_t>(DType::F64) + 1);

template<class T>
const T* lookup(const std::vector<T>& entries, std::string_view T::* member,
                std::string_view key) noexcept {
    const auto it = std::lower_bound(entries.begin(), entries.end(), key,
        [member](const T& entry, std::string_view name) { return entry.*member < name; });
    return it != entries.end() && (*it).*member == key ? &*it : nullptr;
}

// Sorting avoids hash collision attacks and leaves a binary-searchable index.
template<class T>
bool sort_unique(std::vector<T>& entries, std::string_view T::* member) {
    const auto less = [member](const T& a, const T& b) { return a.*member < b.*member; };
    if (!std::is_sorted(entries.begin(), entries.end(), less))
        std::sort(entries.begin(), entries.end(), less);
    return std::adjacent_find(entries.begin(), entries.end(),
        [member](const T& a, const T& b) { return a.*member == b.*member; }) == entries.end();
}
} // namespace

std::string_view dtype_name(DType dtype) noexcept {
    const auto i = static_cast<std::size_t>(dtype);
    return i < std::size(types) ? types[i].name : std::string_view{};
}

std::uint64_t element_size(DType dtype) noexcept {
    const auto i = static_cast<std::size_t>(dtype);
    return i < std::size(types) ? types[i].size : 0;
}

std::string_view Error::message() const noexcept {
    switch (code) {
    case ErrorCode::truncated_prefix: return "missing header length";
    case ErrorCode::header_too_large: return "header exceeds configured limit";
    case ErrorCode::truncated_header: return "header extends past file";
    case ErrorCode::invalid_json: return "invalid JSON syntax or escape";
    case ErrorCode::invalid_utf8: return "invalid UTF-8";
    case ErrorCode::invalid_schema: return "missing or unknown tensor field";
    case ErrorCode::duplicate_key: return "duplicate key";
    case ErrorCode::invalid_dtype: return "unsupported dtype";
    case ErrorCode::invalid_number: return "expected unsigned decimal integer";
    case ErrorCode::limit_exceeded: return "configured resource limit exceeded";
    case ErrorCode::size_overflow: return "byte count or aligned offset overflow";
    case ErrorCode::size_mismatch: return "shape and dtype disagree with data offsets";
    case ErrorCode::invalid_range: return "reversed byte range";
    case ErrorCode::out_of_bounds: return "range extends past file";
    case ErrorCode::overlap: return "overlapping tensor payloads";
    case ErrorCode::invalid_options: return "max_io_bytes must be a positive sector multiple";
    case ErrorCode::unknown_tensor: return "tensor name not found";
    }
    return "unknown error";
}

const Tensor* FileView::find(std::string_view name) const noexcept {
    return lookup(tensors_, &Tensor::name, name);
}

const MetadataEntry* FileView::find_metadata(std::string_view key) const noexcept {
    return lookup(metadata_, &MetadataEntry::key, key);
}

namespace detail {
class Parser {
public:
    Parser(std::span<const std::byte> file, std::string_view header, ParseOptions options)
        : file_(file), options_(options), json_(header, result_.decoded_) {
        result_.file_size_ = file.size();
        result_.payload_offset_ = 8 + header.size();
    }

    Result<FileView> run() {
        if (!json_.object([this](std::string_view key) { return entry(key); }) ||
            !json_.finish()) return json_.error();
        if (!sort_unique(result_.tensors_, &Tensor::name) ||
            !sort_unique(result_.metadata_, &MetadataEntry::key))
            return Error{ErrorCode::duplicate_key, result_.payload_offset_};
        if (options_.check_overlap && overlaps())
            return Error{ErrorCode::overlap, result_.payload_offset_};
        return std::move(result_);
    }

private:
    bool entry(std::string_view name) {
        if (name == "__metadata__") {
            if (seen_metadata_) return json_.fail(ErrorCode::duplicate_key);
            seen_metadata_ = true;
            return json_.object([this](std::string_view key) {
                if (!allow_entry()) return false;
                std::string_view value;
                if (!json_.string(value)) return false;
                result_.metadata_.push_back({key, value});
                return true;
            });
        }

        if (!allow_entry()) return false;
        Tensor tensor{name, {}, {}, {}, {}};
        unsigned fields = 0;
        if (!json_.object([&](std::string_view key) {
            const unsigned flag = key == "dtype" ? 1u : key == "shape" ? 2u :
                                  key == "data_offsets" ? 4u : 0u;
            if (!flag) return json_.fail(ErrorCode::invalid_schema);
            if (fields & flag) return json_.fail(ErrorCode::duplicate_key);
            fields |= flag;
            if (flag == 1) return dtype(tensor.dtype);
            if (flag == 2) return shape(tensor.shape);
            return offsets(tensor.file_range);
        })) return false;
        if (fields != 7) return json_.fail(ErrorCode::invalid_schema);
        if (!validate(tensor)) return false;
        result_.tensors_.push_back(std::move(tensor));
        return true;
    }

    bool allow_entry() {
        return result_.tensors_.size() + result_.metadata_.size() < options_.max_entries ||
               json_.fail(ErrorCode::limit_exceeded);
    }

    bool dtype(DType& value) {
        std::string_view name;
        if (!json_.string(name)) return false;
        for (std::size_t i = 0; i < std::size(types); ++i) {
            if (types[i].name == name) {
                value = static_cast<DType>(i);
                return true;
            }
        }
        return json_.fail(ErrorCode::invalid_dtype);
    }

    bool shape(std::vector<std::uint64_t>& dims) {
        if (!json_.expect('[')) return false;
        json_.whitespace();
        if (json_.take(']')) return true;
        for (;;) {
            if (dims.size() >= options_.max_rank) return json_.fail(ErrorCode::limit_exceeded);
            std::uint64_t dim;
            if (!json_.number(dim)) return false;
            dims.push_back(dim);
            json_.whitespace();
            if (json_.take(']')) return true;
            if (!json_.expect(',')) return false;
            json_.whitespace();
        }
    }

    bool offsets(ByteRange& range) {
        if (!json_.expect('[')) return false;
        json_.whitespace();
        if (!json_.number(range.begin)) return false;
        json_.whitespace();
        if (!json_.expect(',')) return false;
        json_.whitespace();
        if (!json_.number(range.end)) return false;
        json_.whitespace();
        return json_.expect(']');
    }

    bool validate(Tensor& tensor) {
        auto& [begin, end] = tensor.file_range;
        if (begin > end) return json_.fail(ErrorCode::invalid_range);
        const auto base = result_.payload_offset_;
        if (end > file_.size() - base) return json_.fail(ErrorCode::out_of_bounds);

        // Scalars have one element. Any zero dimension makes the product zero,
        // even if an earlier partial product would overflow.
        const auto& dims = tensor.shape;
        auto bytes = element_size(tensor.dtype);
        if (std::find(dims.begin(), dims.end(), 0u) != dims.end()) {
            bytes = 0;
        } else {
            for (const auto dim : dims) {
                if (bytes > std::numeric_limits<std::uint64_t>::max() / dim)
                    return json_.fail(ErrorCode::size_overflow);
                bytes *= dim;
            }
        }
        if (end - begin != bytes) return json_.fail(ErrorCode::size_mismatch);
        begin += base;
        end += base;
        tensor.bytes = file_.subspan(static_cast<std::size_t>(begin), static_cast<std::size_t>(bytes));
        return true;
    }

    bool overlaps() const {
        std::vector<ByteRange> ranges;
        ranges.reserve(result_.tensors_.size());
        for (const auto& tensor : result_.tensors_)
            if (!tensor.bytes.empty()) ranges.push_back(tensor.file_range);
        const auto less = [](ByteRange a, ByteRange b) { return a.begin < b.begin; };
        if (!std::is_sorted(ranges.begin(), ranges.end(), less))
            std::sort(ranges.begin(), ranges.end(), less);
        return std::adjacent_find(ranges.begin(), ranges.end(),
            [](ByteRange a, ByteRange b) { return b.begin < a.end; }) != ranges.end();
    }

    std::span<const std::byte> file_;
    ParseOptions options_;
    FileView result_;
    Json json_;
    bool seen_metadata_ = false;
};
} // namespace detail

Result<FileView> parse(std::span<const std::byte> file, ParseOptions options) {
    if (file.size() < 8) return Error{ErrorCode::truncated_prefix, file.size()};
    std::uint64_t length = 0;
    for (unsigned i = 0; i < 8; ++i)
        length |= std::to_integer<std::uint64_t>(file[i]) << (8u * i);
    if (length > options.max_header_bytes) return Error{ErrorCode::header_too_large, 0};
    if (length > file.size() - 8) return Error{ErrorCode::truncated_header, 8};
    const std::string_view header(reinterpret_cast<const char*>(file.data() + 8),
                                  static_cast<std::size_t>(length));
    return detail::Parser(file, header, options).run();
}

} // namespace safetensors
