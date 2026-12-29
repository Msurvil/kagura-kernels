#include "imatrix/codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <istream>
#include <ostream>
#include <utility>

namespace imatrix {
namespace {

constexpr auto crc_table = [] {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < table.size(); ++i) {
        auto value = i;
        for (int bit = 0; bit < 8; ++bit)
            value = (value >> 1) ^ ((value & 1) ? 0x82f63b78u : 0u);
        table[i] = value;
    }
    return table;
}();

struct Checksum {
    std::uint32_t state = 0xffffffffu;

    void update(const std::byte* bytes, std::size_t size) noexcept {
        for (std::size_t i = 0; i < size; ++i)
            state = crc_table[(state ^ std::to_integer<unsigned>(bytes[i])) & 255] ^ (state >> 8);
    }

    std::uint32_t finish() noexcept {
        return ~std::exchange(state, 0xffffffffu);
    }
};

struct Writer {
    std::ostream* stream;
    std::vector<std::byte>* memory;
    Checksum crc{};

    void put(const void* data, std::size_t size) {
        const auto* bytes = static_cast<const std::byte*>(data);
        if (stream) {
            stream->write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
            if (!*stream) throw std::ios_base::failure("IMX1 write failed");
        } else {
            memory->insert(memory->end(), bytes, bytes + size);
        }
        crc.update(bytes, size);
    }

    void number(std::uint64_t value, unsigned size) {
        std::byte bytes[8];
        for (unsigned i = 0; i < size; ++i) bytes[i] = static_cast<std::byte>(value >> (8 * i));
        put(bytes, size);
    }

    void fp64(double value) { number(std::bit_cast<std::uint64_t>(value), 8); }

    void checksum() {
        number(crc.finish(), 4);
        crc = {};
    }

    void exact(const detail::ExactSum& sum) {
        std::array<std::byte, 80> bytes{};
        std::size_t first = bytes.size(), end = 0;
        for (std::size_t i = 0; i < sum.words.size(); ++i) {
            if (!sum.words[i]) continue;
            for (unsigned j = 0; j < 8; ++j) {
                const auto value = static_cast<std::byte>(sum.words[i] >> (8 * j));
                if (value == std::byte{0}) continue;
                const auto pos = 8 * i + j;
                bytes[pos] = value;
                first = std::min(first, pos);
                end = pos + 1;
            }
        }
        if (end == 0) {
            number(255, 1);
            return;
        }
        number(first, 1);
        number(end - first, 1);
        put(bytes.data() + first, end - first);
    }
};

struct Reader {
    std::istream* stream;
    std::span<const std::byte> remaining;
    Checksum crc{};

    void get(void* data, std::size_t size) {
        if (stream) {
            stream->read(static_cast<char*>(data), static_cast<std::streamsize>(size));
            if (!*stream) throw FormatError("truncated IMX1 stream");
        } else {
            if (size > remaining.size()) throw FormatError("truncated IMX1 buffer");
            std::memcpy(data, remaining.data(), size);
            remaining = remaining.subspan(size);
        }
        crc.update(static_cast<const std::byte*>(data), size);
    }

    std::uint64_t number(unsigned size) {
        std::byte bytes[8];
        get(bytes, size);
        std::uint64_t value = 0;
        for (unsigned i = 0; i < size; ++i)
            value |= std::to_integer<std::uint64_t>(bytes[i]) << (8 * i);
        return value;
    }

    double fp64() {
        const double value = std::bit_cast<double>(number(8));
        if (!std::isfinite(value)) throw FormatError("non-finite statistic");
        return value;
    }

    void checksum() {
        const auto expected = crc.finish();
        if (number(4) != expected) throw FormatError("IMX1 checksum mismatch");
        crc = {};
    }

    void exact(detail::ExactSum& sum) {
        const auto first = static_cast<std::size_t>(number(1));
        if (first == 255) return;
        const auto size = static_cast<std::size_t>(number(1));
        std::array<std::byte, 80> bytes{};
        if (!size || first + size > bytes.size()) throw FormatError("invalid exact sum length");
        get(bytes.data(), size);
        if (bytes[0] == std::byte{0} || bytes[size - 1] == std::byte{0})
            throw FormatError("noncanonical exact sum");
        for (std::size_t i = 0; i < size; ++i) {
            const auto pos = first + i;
            sum.words[pos / 8] |= std::to_integer<std::uint64_t>(bytes[i]) << (8 * (pos % 8));
        }
    }

    void require_end() {
        if (stream ? stream->peek() != std::char_traits<char>::eof() || stream->bad()
                   : !remaining.empty())
            throw FormatError("trailing data or stream failure");
    }
};

constexpr std::uint64_t magic = 0x31584d49; // IMX1, little endian
constexpr unsigned version = 1;

} // namespace

std::uint32_t crc32c(std::span<const std::byte> bytes) noexcept {
    Checksum checksum;
    checksum.update(bytes.data(), bytes.size());
    return checksum.finish();
}

namespace detail {
struct Codec {
    static void save(Writer out, const Collector& stats) {
        if (stats.tensors().size() > 0xffffffffu) throw std::length_error("too many tensors");
        out.number(magic, 4);
        out.number(version, 2);
        out.number(0, 2);
        out.number(stats.tensors().size(), 4);
        out.checksum();
        for (const auto& [name, tensor] : stats.tensors()) {
            if (!tensor.channels()) throw std::invalid_argument("empty tensor width");
            const auto options = tensor.options();
            const unsigned flags = (options.summation == Summation::exact ? 1u : 0u)
                                 | (options.variance ? 2u : 0u) | (options.max_abs ? 4u : 0u);
            out.number(name.size(), 2);
            out.number(flags, 2);
            out.number(tensor.channels(), 4);
            out.number(static_cast<std::uint64_t>(tensor.n_tokens()), 8);
            out.put(name.data(), name.size());
            out.checksum();
            for (std::size_t j = 0; j < tensor.channels(); ++j) {
                if (flags & 1) out.exact(tensor.exact_[j]);
                else out.fp64(tensor.sums_[j]);
                if (options.variance) {
                    out.fp64(tensor.means_[j]);
                    out.fp64(tensor.m2_[j]);
                }
                if (options.max_abs) out.fp64(tensor.peaks_[j]);
            }
            out.checksum();
        }
    }

    static Collector load(Reader in, DecodeLimits limits) {
        if (in.number(4) != magic || in.number(2) != version || in.number(2) != 0)
            throw FormatError("unrecognized IMX1 header");
        const auto count = in.number(4);
        in.checksum();
        if (count > limits.tensors) throw FormatError("tensor limit exceeded");
        Collector result;
        for (std::uint64_t i = 0; i < count; ++i) {
            const auto length = static_cast<std::size_t>(in.number(2));
            const auto flags = in.number(2);
            const auto width = static_cast<std::size_t>(in.number(4));
            const auto tokens = in.number(8);
            if (!length || length > limits.name_bytes || flags > 7 || !width ||
                width > limits.total_channels || tokens > Tensor::max_tokens)
                throw FormatError("invalid or oversized tensor metadata");
            limits.total_channels -= width;
            std::string name(length, '\0');
            in.get(name.data(), length);
            in.checksum();
            if (name.find('\0') != name.npos || result.tensors().contains(name))
                throw FormatError("invalid or duplicate tensor name");
            const Options options{(flags & 1) ? Summation::exact : Summation::fp64,
                                  (flags & 2) != 0, (flags & 4) != 0};
            const auto min_record = ((flags & 1) ? 1u : 8u) + (options.variance ? 16u : 0u)
                                  + (options.max_abs ? 8u : 0u);
            if (!in.stream && width > in.remaining.size() / min_record)
                throw FormatError("incomplete channel data");
            auto& tensor = result.add_tensor(std::move(name), width, options);
            tensor.tokens_ = static_cast<double>(tokens);
            const double bound = std::ldexp(tensor.tokens_, 256);
            for (std::size_t j = 0; j < width; ++j) {
                if (flags & 1) {
                    in.exact(tensor.exact_[j]);
                    tensor.sums_[j] = tensor.exact_[j].rounded();
                } else {
                    tensor.sums_[j] = in.fp64();
                }
                const auto sum = tensor.sums_[j];
                if (sum < 0 || sum > bound || (sum > 0 && sum < 0x1p-298))
                    throw FormatError("impossible sum of squares");
                if (options.variance) {
                    const double mean = tensor.means_[j] = in.fp64();
                    const double m2 = tensor.m2_[j] = in.fp64();
                    if (std::abs(mean) > 0x1p128 || m2 < 0 || m2 > 4 * bound ||
                        (!sum && (mean || m2)) || (tokens < 2 && m2))
                        throw FormatError("invalid variance statistics");
                }
                if (options.max_abs) {
                    const double peak = tensor.peaks_[j] = in.fp64();
                    if (peak < 0 || peak > std::numeric_limits<float>::max() ||
                        (peak == 0) != (sum == 0) || peak * peak > sum)
                        throw FormatError("invalid maximum");
                }
            }
            in.checksum();
        }
        in.require_end();
        return result;
    }
};
} // namespace detail

void write(std::ostream& output, const Collector& stats) {
    detail::Codec::save({&output, nullptr}, stats);
}

Collector read(std::istream& input, DecodeLimits limits) {
    return detail::Codec::load({&input, {}}, limits);
}

std::vector<std::byte> encode(const Collector& stats) {
    std::vector<std::byte> buffer;
    detail::Codec::save({nullptr, &buffer}, stats);
    return buffer;
}

Collector decode(std::span<const std::byte> bytes, DecodeLimits limits) {
    return detail::Codec::load({nullptr, bytes}, limits);
}

} // namespace imatrix
