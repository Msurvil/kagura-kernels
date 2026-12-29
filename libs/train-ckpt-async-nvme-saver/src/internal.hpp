#pragma once

#include <ckpt/checkpoint.hpp>

#include <array>
#include <type_traits>

namespace ckpt::detail {

using ByteView = std::span<const std::byte>;
using Header = std::array<std::byte, 64>;
struct alignas(64) Descriptor {
    std::array<std::byte, 256> data;
};
static_assert(sizeof(Descriptor) == 256);

inline constexpr std::size_t dims_at = 24;
inline constexpr std::size_t name_at = dims_at + max_rank * 8;
inline constexpr std::size_t alignment = 64;

constexpr std::size_t padding(std::uint64_t size) noexcept {
    return (alignment - size % alignment) % alignment;
}

// CKP1 stores integers little endian and never serializes native structs.
template<class UInt>
constexpr UInt read_le(ByteView data, std::size_t at) noexcept {
    static_assert(std::is_unsigned_v<UInt>);
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < sizeof(UInt); ++i)
        value |= std::to_integer<std::uint64_t>(data[at + i]) << (8 * i);
    return static_cast<UInt>(value);
}

template<class UInt>
constexpr void write_le(std::span<std::byte> data, std::size_t at, UInt value) noexcept {
    static_assert(std::is_unsigned_v<UInt>);
    for (std::size_t i = 0; i < sizeof(UInt); ++i)
        data[at + i] = static_cast<std::byte>((value >> (8 * i)) & 255u);
}

bool valid_tensor(std::string_view name, DType dtype, std::span<const std::uint64_t> shape,
                  std::uint64_t length) noexcept;
bool unique_names(std::span<std::string_view> names) noexcept;

class HostBuffer {
public:
    HostBuffer(std::size_t capacity, bool pin);
    ~HostBuffer();
    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;
    std::byte* data() noexcept { return data_; }
private:
    std::byte* data_;
    std::size_t capacity_;
    bool pinned_;
};

class Slot {
public:
    explicit Slot(const SaverOptions& options);
    SubmitResult stage(Metadata metadata, std::span<const TensorView> tensors) noexcept;
    void commit(const SaverOptions& options);
private:
    std::size_t max_bytes_;
    HostBuffer payload_;
    std::vector<Descriptor> descriptors_;
    std::vector<std::string_view> names_;
    Metadata metadata_{};
    std::uint32_t count_{};
    std::size_t used_{};
};

struct Candidate {
    std::uint64_t step;
    std::filesystem::path path;
};
std::vector<Candidate> candidates(const std::filesystem::path& directory);
void publish(const SaverOptions& options, std::uint64_t step, ByteView header,
             ByteView descriptors, ByteView payload);

} // namespace ckpt::detail
