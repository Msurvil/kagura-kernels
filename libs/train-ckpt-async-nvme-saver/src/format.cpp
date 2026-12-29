#include "internal.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <iterator>
#include <stdexcept>

namespace ckpt::detail {
namespace {

std::size_t slot_capacity(const SaverOptions& options) {
    if (options.max_tensors == 0 || options.max_tensors > max_tensor_count ||
        options.max_snapshot_bytes == 0 || options.directory.empty())
        throw std::invalid_argument("Invalid checkpoint directory or slot capacity");

    const auto gaps = (alignment - 1) * options.max_tensors;
    const auto overhead = sizeof(Header) + sizeof(Descriptor) * options.max_tensors + gaps;
    if (options.max_snapshot_bytes > std::numeric_limits<std::size_t>::max() - overhead)
        throw std::invalid_argument("Checkpoint size overflow");
    return options.max_snapshot_bytes + gaps;
}

} // namespace

bool valid_tensor(std::string_view name, DType dtype, std::span<const std::uint64_t> shape,
                  std::uint64_t length) noexcept {
    if (name.empty() || name.size() > max_name_bytes || name.find('\0') != name.npos ||
        shape.size() > max_rank)
        return false;
    constexpr std::uint8_t widths[] = {0, 1, 1, 2, 2, 4, 4, 8, 8, 2, 2, 4, 8};
    const auto code = static_cast<std::uint8_t>(dtype);
    if (code == 0 || code >= std::size(widths)) return false;
    if (std::find(shape.begin(), shape.end(), 0) != shape.end()) return length == 0;
    std::uint64_t bytes = widths[code];
    for (auto dim : shape) {
        if (dim > length / bytes) return false;
        bytes *= dim;
    }
    return bytes == length;
}

bool unique_names(std::span<std::string_view> names) noexcept {
    std::sort(names.begin(), names.end());
    return std::adjacent_find(names.begin(), names.end()) == names.end();
}

Slot::Slot(const SaverOptions& options)
    : max_bytes_(options.max_snapshot_bytes),
      payload_(slot_capacity(options), options.pin_memory),
      descriptors_(options.max_tensors), names_(options.max_tensors) {}

SubmitResult Slot::stage(Metadata metadata, std::span<const TensorView> tensors) noexcept {
    if (tensors.empty()) return SubmitResult::invalid;
    if (tensors.size() > descriptors_.size()) return SubmitResult::too_large;

    const auto base = sizeof(Header) + sizeof(Descriptor) * tensors.size();
    std::size_t raw = 0;
    std::size_t cursor = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        const auto length = t.bytes.size();
        if (!valid_tensor(t.name, t.dtype, t.shape, length)) return SubmitResult::invalid;
        if (length > max_bytes_ - raw) return SubmitResult::too_large;
        raw += length;

        auto& d = descriptors_[i].data;
        d.fill(std::byte{});
        write_le<std::uint64_t>(d, 0, base + cursor);
        write_le<std::uint64_t>(d, 8, length);
        write_le<std::uint16_t>(d, 20, static_cast<std::uint16_t>(t.name.size()));
        d[22] = static_cast<std::byte>(t.dtype);
        d[23] = static_cast<std::byte>(t.shape.size());
        for (std::size_t j = 0; j < t.shape.size(); ++j)
            write_le(d, dims_at + j * 8, t.shape[j]);
        std::memcpy(d.data() + name_at, t.name.data(), t.name.size());
        names_[i] = {reinterpret_cast<const char*>(d.data() + name_at), t.name.size()};
        cursor += length + padding(length);
    }
    if (!unique_names(std::span(names_).first(tensors.size()))) return SubmitResult::invalid;

    cursor = 0;
    for (const auto& t : tensors) {
        const auto length = t.bytes.size();
        if (length != 0) std::memcpy(payload_.data() + cursor, t.bytes.data(), length);
        cursor += length;
        const auto gap = padding(length);
        if (gap != 0) std::memset(payload_.data() + cursor, 0, gap);
        cursor += gap;
    }
    metadata_ = metadata;
    count_ = static_cast<std::uint32_t>(tensors.size());
    used_ = cursor;
    return SubmitResult::accepted;
}

void Slot::commit(const SaverOptions& options) {
    auto descriptors = std::span(descriptors_).first(count_);
    const auto base = sizeof(Header) + descriptors.size_bytes();
    const ByteView payload{payload_.data(), used_};
    for (auto& descriptor : descriptors) {
        auto& d = descriptor.data;
        const auto start = static_cast<std::size_t>(read_le<std::uint64_t>(d, 0) - base);
        const auto length = static_cast<std::size_t>(read_le<std::uint64_t>(d, 8));
        write_le(d, 16, crc32c(payload.subspan(start, length)));
    }

    Header h{};
    std::memcpy(h.data(), "CKP1", 4);
    write_le<std::uint16_t>(h, 4, 1);
    write_le<std::uint16_t>(h, 6, sizeof(Descriptor));
    write_le(h, 8, metadata_.step);
    write_le(h, 16, metadata_.epoch);
    write_le(h, 24, std::bit_cast<std::uint64_t>(metadata_.loss));
    write_le(h, 32, count_);
    write_le<std::uint64_t>(h, 40, base + used_);
    const auto index = std::as_bytes(descriptors);
    write_le(h, 48, crc32c(index));
    write_le(h, 60, crc32c(ByteView(h).first(60)));
    publish(options, metadata_.step, h, index, payload);
}

} // namespace ckpt::detail
