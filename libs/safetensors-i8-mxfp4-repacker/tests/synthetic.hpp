#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace synthetic {

using Buffer = std::vector<std::uint8_t>;

inline std::uint64_t length(const Buffer& file) {
    std::uint64_t n = 0;
    for (unsigned i = 0; i < 8; ++i) n |= std::uint64_t(file.at(i)) << (8 * i);
    return n;
}

inline Buffer file(std::string_view json, std::span<const std::uint8_t> payload = {}) {
    Buffer bytes;
    bytes.reserve(8 + json.size() + payload.size());
    const std::uint64_t n = json.size();
    for (unsigned i = 0; i < 8; ++i) bytes.push_back(static_cast<std::uint8_t>(n >> (8 * i)));
    for (char c : json) bytes.push_back(static_cast<std::uint8_t>(c));
    for (auto byte : payload) bytes.push_back(byte);
    return bytes;
}

// Indexable deterministic data covers all scales, signs, and both zero codes.
inline std::uint8_t code(std::size_t index) {
    auto value = static_cast<std::uint32_t>(index) * 2654435761u;
    return static_cast<std::uint8_t>((value ^ (value >> 17)) & 15u);
}

inline std::uint8_t scale(std::size_t block) {
    return static_cast<std::uint8_t>(block * 73 + 127);
}

class Tensors {
public:
    // Names and shapes are already JSON-escaped for constructing syntax tests.
    void add(const std::string& name, const std::string& dtype, const std::string& shape,
             const Buffer& bytes) {
        if (json_.size() > 1) json_ += ',';
        json_ += "\"" + name + "\":{\"data_offsets\":[" + std::to_string(data_.size());
        data_.insert(data_.end(), bytes.begin(), bytes.end());
        json_ += "," + std::to_string(data_.size()) + "],\"shape\":" + shape +
                 ",\"dtype\":\"" + dtype + "\"}";
    }

    void matrix(const std::string& prefix, std::size_t rows, std::size_t cols, bool packed) {
        Buffer weights(rows * cols / (packed ? 2 : 1));
        Buffer scales(rows * cols / 32);
        for (std::size_t i = 0; i < weights.size(); ++i)
            weights[i] = packed ? static_cast<std::uint8_t>(code(i * 2) + 16 * code(i * 2 + 1))
                                : code(i);
        for (std::size_t i = 0; i < scales.size(); ++i) scales[i] = scale(i);
        const auto start = "[" + std::to_string(rows) + ",";
        add(prefix + ".weight_scale", "U8", start + std::to_string(cols / 32) + "]", scales);
        add(prefix + ".weight", packed ? "U8" : "I8",
            start + std::to_string(cols / (packed ? 2 : 1)) + "]", weights);
    }

    Buffer finish() const {
        std::string json = json_ + "}";
        while (json.size() % 8) json += ' ';
        return file(json, data_);
    }

private:
    std::string json_ = "{";
    Buffer data_;
};

inline Buffer matrix(std::size_t rows, std::size_t cols, bool packed) {
    Tensors tensors;
    tensors.matrix("expert", rows, cols, packed);
    return tensors.finish();
}

} // namespace synthetic
