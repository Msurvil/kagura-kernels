#include <fpverify/harness.hpp>

#include <algorithm>
#include <bit>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>

namespace fpverify {
namespace {

using Byte = unsigned char;
constexpr std::size_t block_size = 2048;

// All integer fields and IEEE floating-point payloads are little endian.
void put(Byte* ptr, std::uint32_t x, unsigned bytes = 4) {
    for (unsigned i = 0; i < bytes; ++i) ptr[i] = static_cast<Byte>(x >> (8 * i));
}

std::uint32_t get(const Byte* ptr, unsigned bytes = 4) {
    std::uint32_t x = 0;
    for (unsigned i = 0; i < bytes; ++i) x |= std::uint32_t{ptr[i]} << (8 * i);
    return x;
}

void send(std::ostream& out, const Byte* data, std::size_t n) {
    if (!out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n)))
        throw std::runtime_error("dump write failed");
}

void receive(std::istream& in, Byte* data, std::size_t n) {
    if (!in.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(n)))
        throw std::runtime_error("truncated or unreadable dump");
}

void validate(Precision precision, std::uint32_t count) {
    if (precision != Precision::FP32 && precision != Precision::FP16 && precision != Precision::BF16)
        throw std::runtime_error("unknown dump precision");
    if (!count) throw std::runtime_error("empty dump");
}

std::uint64_t check_record(std::uint64_t last, std::uint32_t id, Kind kind, std::size_t width) {
    if (kind != Kind::Activation && kind != Kind::Logits)
        throw std::runtime_error("unknown record kind");
    if (!width || width > std::numeric_limits<std::uint32_t>::max())
        throw std::runtime_error("invalid tensor width");
    const auto key = (std::uint64_t{id} << 8) | static_cast<Byte>(kind);
    if (key <= last) throw std::runtime_error("duplicate or out-of-order record");
    return key;
}

// Discard low bits with round-to-nearest, ties-to-even.
std::uint32_t rounded(std::uint32_t x, unsigned shift) {
    const auto half = 1u << (shift - 1);
    return (x + (half - 1) + ((x >> shift) & 1u)) >> shift;
}

std::uint32_t encode(float x, Precision precision) {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    if (precision == Precision::FP32) return bits;
    const auto sign = (bits >> 16) & 0x8000u;
    const auto mag = bits & 0x7fffffffu;
    if (precision == Precision::BF16)
        return sign | (mag > 0x7f800000u ? 0x7fc0u : rounded(mag, 16));
    if (mag > 0x7f800000u) return sign | 0x7e00u;
    if (mag >= 0x47800000u) return sign | 0x7c00u;
    if (mag >= 0x38800000u) return sign | (rounded(mag, 13) - 0x1c000u);
    if (mag < 0x33000000u) return sign;
    const auto mantissa = (mag & 0x7fffffu) | 0x800000u;
    return sign | rounded(mantissa, 126 - (mag >> 23));
}

float decode(std::uint32_t raw, Precision precision) {
    if (precision == Precision::FP32) return std::bit_cast<float>(raw);
    if (precision == Precision::BF16) return std::bit_cast<float>(raw << 16);
    const auto sign = (raw & 0x8000u) << 16;
    const auto exp = (raw >> 10) & 31u;
    const auto frac = raw & 1023u;
    if (!exp) {
        const float x = static_cast<float>(frac) * 0x1p-24f;
        return sign ? -x : x;
    }
    const auto exponent = exp == 31 ? 255u : exp + 112u;
    return std::bit_cast<float>(sign | (exponent << 23) | (frac << 13));
}

} // namespace

DumpWriter::DumpWriter(std::ostream& output, Precision precision, std::uint32_t count)
    : output_(output), precision_(precision), remaining_(count) {
    validate(precision, count);
    Byte header[12]{'F', 'P', 'V', 'D', 1, static_cast<Byte>(precision)};
    put(header + 8, count);
    send(output_, header, sizeof header);
}

void DumpWriter::write(std::uint32_t layer, Kind kind, Values values) {
    if (!remaining_) throw std::runtime_error("too many dump records");
    last_key_ = check_record(last_key_, layer, kind, values.size());
    Byte header[12]{};
    put(header, layer);
    header[4] = static_cast<Byte>(kind);
    put(header + 8, static_cast<std::uint32_t>(values.size()));
    send(output_, header, sizeof header);

    const unsigned bytes = precision_ == Precision::FP32 ? 4 : 2;
    Byte buffer[block_size * 4];
    while (!values.empty()) {
        const auto n = std::min(values.size(), block_size);
        for (std::size_t i = 0; i < n; ++i)
            put(buffer + i * bytes, encode(values[i], precision_), bytes);
        send(output_, buffer, n * bytes);
        values = values.subspan(n);
    }
    --remaining_;
}

void DumpWriter::finish() {
    if (remaining_) throw std::runtime_error("missing dump records");
    if (!output_.flush()) throw std::runtime_error("dump flush failed");
}

DumpReader::DumpReader(std::istream& input) : input_(input) {
    Byte header[12];
    receive(input_, header, sizeof header);
    if (header[0] != 'F' || header[1] != 'P' || header[2] != 'V' || header[3] != 'D'
        || header[4] != 1 || header[6] || header[7])
        throw std::runtime_error("invalid dump header or unsupported version");
    precision_ = static_cast<Precision>(header[5]);
    count_ = remaining_ = get(header + 8);
    validate(precision_, count_);
}

bool DumpReader::read(Record& record) {
    if (!remaining_) return false;
    Byte header[12];
    receive(input_, header, sizeof header);
    record.layer = get(header);
    record.kind = static_cast<Kind>(header[4]);
    const auto width = get(header + 8);
    if (header[5] || header[6] || header[7]) throw std::runtime_error("invalid record header");
    last_key_ = check_record(last_key_, record.layer, record.kind, width);

    const unsigned bytes = precision_ == Precision::FP32 ? 4 : 2;
    Byte buffer[block_size * 4];
    record.values.clear();
    // Grow only after receiving payload, even for an untrusted width field.
    while (record.values.size() < width) {
        const auto offset = record.values.size();
        const auto n = std::min(width - offset, block_size);
        receive(input_, buffer, n * bytes);
        record.values.resize(offset + n);
        for (std::size_t i = 0; i < n; ++i)
            record.values[offset + i] = decode(get(buffer + i * bytes, bytes), precision_);
    }
    if (--remaining_ == 0) {
        if (input_.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("trailing bytes in dump");
        if (input_.bad()) throw std::runtime_error("dump read failed");
    }
    return true;
}

} // namespace fpverify
