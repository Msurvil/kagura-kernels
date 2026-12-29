#include "ortho_lora/gguf.hpp"
#include "wire.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <utility>

namespace ortho_lora {
namespace {
using namespace wire;

struct Writer {
    std::vector<std::byte> bytes;

    void integer(std::uint64_t value, unsigned count) {
        for (unsigned i = 0; i < count; ++i) {
            bytes.push_back(static_cast<std::byte>(value & 255u));
            value >>= 8;
        }
    }
    void u32(std::uint32_t value) { integer(value, 4); }
    void u64(std::uint64_t value) { integer(value, 8); }
    void string(std::string_view value) {
        u64(value.size());
        const auto raw = std::as_bytes(std::span(value));
        bytes.insert(bytes.end(), raw.begin(), raw.end());
    }
    void text_pair(std::string_view key, std::string_view value) {
        string(key);
        u32(string_type);
        string(value);
    }

    void tensor(std::span<const float> values, TensorError& error) {
        if (error.precision == Precision::fp32) {
            if constexpr (std::endian::native == std::endian::little) {
                const std::size_t begin = bytes.size();
                bytes.resize(add(begin, values.size_bytes()));
                std::memcpy(bytes.data() + begin, values.data(), values.size_bytes());
            } else {
                for (float v : values) u32(std::bit_cast<std::uint32_t>(v));
            }
            return;
        }
        const bool half = error.precision == Precision::fp16;
        double squares = 0;
        for (float v : values) {
            const auto bits = half ? detail::to_fp16(v) : detail::to_bf16(v);
            const auto restored = half ? detail::from_fp16(bits) : detail::from_bf16(bits);
            if (!std::isfinite(restored)) throw std::overflow_error("16-bit tensor overflow");
            const double delta = std::abs(static_cast<double>(v) - restored);
            error.changed += delta != 0;
            error.max_abs = std::max(error.max_abs, delta);
            squares += delta * delta;
            integer(bits, 2);
        }
        error.rmse = std::sqrt(squares / static_cast<double>(values.size()));
    }
};
} // namespace

EncodedAdapter encode_gguf(const Adapter& adapter, ExportOptions options) {
    detail::check_adapter(adapter);
    check_text(adapter.architecture);
    check_alignment(options.alignment);
    Writer out;
    ExportReport report{};
    const auto count = multiply(adapter.layers.size(), 2);
    report.tensors.reserve(count);
    out.u32(magic);
    out.u32(version);
    out.u64(count);
    out.u64(5);
    out.text_pair("general.architecture", adapter.architecture);
    out.text_pair("general.type", "adapter");
    out.text_pair("adapter.type", "lora");
    out.string("adapter.lora.alpha");
    out.u32(float_type);
    out.u32(std::bit_cast<std::uint32_t>(adapter.alpha));
    out.string("general.alignment");
    out.u32(uint_type);
    out.u32(options.alignment);

    std::size_t offset = 0;
    auto describe = [&](std::string name, std::size_t cols, std::size_t rows, Precision original) {
        check_name(name);
        const auto type = options.precision.value_or(original);
        const auto elements = multiply(cols, rows);
        out.string(name);
        out.u32(2);
        out.u64(cols);
        out.u64(rows);
        out.u32(static_cast<std::uint32_t>(type));
        out.u64(offset);
        report.tensors.push_back({std::move(name), type, elements, 0, 0, 0});
        offset = aligned(add(offset, multiply(elements, width(type))), options.alignment);
    };
    for (const auto& layer : adapter.layers) {
        const auto s = layer.shape;
        describe(layer.name + ".lora_a", s.in, s.rank, layer.a_type);
        describe(layer.name + ".lora_b", s.rank, s.out, layer.b_type);
    }

    const auto start = aligned(out.bytes.size(), options.alignment);
    report.bytes = add(start, offset);
    out.bytes.reserve(report.bytes);
    out.bytes.resize(start);
    std::size_t index = 0;
    for (const auto& layer : adapter.layers) {
        for (const auto* values : {&layer.a, &layer.b}) {
            out.tensor(*values, report.tensors[index++]);
            out.bytes.resize(aligned(out.bytes.size(), options.alignment));
        }
    }
    return {std::move(out.bytes), std::move(report)};
}

ExportReport write_gguf(const std::filesystem::path& path, const Adapter& adapter, ExportOptions options) {
    auto encoded = encode_gguf(adapter, options);
    if (!std::in_range<std::streamsize>(encoded.bytes.size()))
        throw std::overflow_error("GGUF too large for file stream");
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(encoded.bytes.data()),
               static_cast<std::streamsize>(encoded.bytes.size()));
    file.close();
    if (!file) throw std::runtime_error("cannot write GGUF file");
    return std::move(encoded.report);
}

Adapter read_gguf(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = file.tellg();
    if (!std::in_range<std::size_t>(size) || !std::in_range<std::streamsize>(size))
        throw std::runtime_error("cannot determine GGUF file length");
    std::vector<std::byte> bytes(static_cast<std::size_t>(size));
    file.seekg(0);
    if (size) file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
    if (!file) throw std::runtime_error("cannot read GGUF file");
    return decode_gguf(bytes);
}
} // namespace ortho_lora
