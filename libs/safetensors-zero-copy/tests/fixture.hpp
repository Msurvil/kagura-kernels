// SPDX-License-Identifier: MIT
#pragma once

#include <safetensors/safetensors.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fixture {
using Bytes = std::vector<std::byte>;

inline void prefix(Bytes& file, std::uint64_t size) {
    for (unsigned i = 0; i < 8; ++i)
        file.at(i) = static_cast<std::byte>((size >> (8u * i)) & 0xffu);
}

inline Bytes raw_file(std::string_view json, std::size_t payload = 0) {
    Bytes file(8);
    prefix(file, json.size());
    const auto header = std::as_bytes(std::span(json));
    file.insert(file.end(), header.begin(), header.end());
    for (std::size_t i = 0; i < payload; ++i)
        file.push_back(static_cast<std::byte>(i % 251));
    return file;
}

inline std::string quote(std::string_view text) {
    constexpr char hex[] = "0123456789abcdef";
    std::string result = "\"";
    for (const char ch : text) {
        const auto byte = static_cast<unsigned char>(ch);
        if (byte < 32) {
            result += "\\u00";
            result += hex[byte >> 4];
            result += hex[byte & 15];
        } else {
            if (ch == '\\' || ch == '"') result += '\\';
            result += ch;
        }
    }
    result += '"';
    return result;
}

class Builder {
public:
    Builder& metadata(std::string_view key, std::string_view value) {
        if (!metadata_.empty()) metadata_ += ',';
        metadata_ += quote(key) + ":" + quote(value);
        return *this;
    }

    Builder& tensor(std::string_view name, safetensors::DType dtype,
                    std::initializer_list<std::uint64_t> dims) {
        auto bytes = safetensors::element_size(dtype);
        if (!bytes) throw std::invalid_argument("unknown dtype");
        if (std::find(dims.begin(), dims.end(), 0u) != dims.end()) bytes = 0;
        std::string shape;
        for (auto dim : dims) {
            if (dim && bytes > std::numeric_limits<std::size_t>::max() / dim)
                throw std::overflow_error("fixture tensor too large");
            bytes *= dim;
            if (!shape.empty()) shape += ',';
            shape += std::to_string(dim);
        }
        if (bytes > std::numeric_limits<std::size_t>::max() - payload_)
            throw std::overflow_error("fixture payload too large");
        if (!fields_.empty()) fields_ += ',';
        fields_ += quote(name) + ":{\"dtype\":" + quote(safetensors::dtype_name(dtype)) +
            ",\"shape\":[" + shape + "],\"data_offsets\":[" + std::to_string(payload_) + ",";
        payload_ += static_cast<std::size_t>(bytes);
        fields_ += std::to_string(payload_) + "]}";
        return *this;
    }

    [[nodiscard]] Bytes finish() const {
        std::string json = "{";
        if (!metadata_.empty()) {
            json += "\"__metadata__\":{" + metadata_ + "}";
            if (!fields_.empty()) json += ',';
        }
        json += fields_ + "}";
        while (json.size() % 8) json += ' ';
        return raw_file(json, payload_);
    }

private:
    std::string fields_;
    std::string metadata_;
    std::size_t payload_ = 0;
};
} // namespace fixture
