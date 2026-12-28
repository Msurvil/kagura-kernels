// SPDX-License-Identifier: MIT
#pragma once

#include <gguf/index.hpp>

#include <initializer_list>
#include <string>

namespace fixture {

using gguf::GgmlType;
using gguf::ValueType;
using Bytes = std::vector<std::byte>;

struct Fields {
    std::size_t name, rank, dims, type, offset;
};

// Test-only encoder for small, trusted shapes. Patch fields after finish() to
// create malformed inputs without running the encoder on untrusted sizes.
class Writer {
    std::uint32_t alignment_;
    std::endian order_;
    std::uint64_t keys_{}, tensors_{}, data_bytes_{};

    std::uint64_t align(std::uint64_t n) const {
        return (n + alignment_ - 1) / alignment_ * alignment_;
    }

public:
    Bytes bytes;
    std::size_t directory_size{};
    std::uint64_t data_offset{}, file_size{};

    explicit Writer(std::uint32_t alignment = 32, std::endian order = std::endian::little)
        : alignment_(alignment), order_(order) {
        bytes.reserve(256);
        for (char c : std::string_view("GGUF")) bytes.push_back(static_cast<std::byte>(c));
        put<std::uint32_t>(3);
        put<std::uint64_t>(0);
        put<std::uint64_t>(0);
        if (alignment != 32) scalar("general.alignment", ValueType::u32, alignment);
    }

    template<class T> void patch(std::size_t at, T v) {
        auto raw = std::bit_cast<std::array<std::byte, sizeof(T)>>(v);
        if (order_ != std::endian::native) std::reverse(raw.begin(), raw.end());
        for (auto b : raw) bytes.at(at++) = b;
    }

    template<class T> void put(T v) {
        const auto at = bytes.size();
        bytes.resize(at + sizeof(T));
        patch(at, v);
    }

    void string(std::string_view s) {
        put<std::uint64_t>(s.size());
        for (char c : s) bytes.push_back(static_cast<std::byte>(c));
    }

    std::size_t key(std::string_view name, ValueType type) {
        ++keys_;
        string(name);
        put(type);
        return bytes.size();
    }

    template<class T> std::size_t scalar(std::string_view name, ValueType type, T v) {
        const auto at = key(name, type);
        put(v);
        return at;
    }

    void elements(ValueType type, std::uint64_t count) {
        put(type);
        put(count);
    }

    Fields tensor(std::string_view name, GgmlType type,
                  std::initializer_list<std::uint64_t> dims) {
        ++tensors_;
        Fields fields{};
        fields.name = bytes.size();
        string(name);
        fields.rank = bytes.size();
        put(static_cast<std::uint32_t>(dims.size()));
        fields.dims = bytes.size();
        std::uint64_t count = 1;
        for (auto dim : dims) {
            put(dim);
            count *= dim;
        }
        fields.type = bytes.size();
        put(type);
        fields.offset = bytes.size();
        data_bytes_ = align(data_bytes_);
        put(data_bytes_);
        const auto block = gguf::block_layout(type);
        data_bytes_ += count / block.elements * block.bytes;
        return fields;
    }

    void finish(bool include_payload = true) {
        patch(8, tensors_);
        patch(16, keys_);
        directory_size = bytes.size();
        data_offset = align(bytes.size());
        file_size = data_offset + data_bytes_;
        if (include_payload) {
            bytes.resize(static_cast<std::size_t>(data_offset));
            bytes.resize(static_cast<std::size_t>(file_size), std::byte{0x5a});
        }
    }
};

inline Writer sample(std::endian order = std::endian::little) {
    Writer w(128, order);
    w.key("model", ValueType::string);
    w.string("sample");
    w.key("tokens", ValueType::array);
    w.elements(ValueType::string, 3);
    w.string("alpha");
    w.string("");
    w.string("beta");
    w.key("nested", ValueType::array);
    w.elements(ValueType::array, 2);
    w.elements(ValueType::i32, 1);
    w.put<std::int32_t>(-9);
    w.elements(ValueType::boolean, 2);
    w.put<std::uint8_t>(1);
    w.put<std::uint8_t>(0);
    w.tensor("up", GgmlType::F32, {3, 2, 2, 2});
    w.tensor("down", GgmlType::F16, {5});
    w.tensor("gate", GgmlType::BF16, {2, 3});
    w.tensor("q8", GgmlType::Q8_0, {64, 2});
    w.tensor("q4", GgmlType::Q4_K, {256, 3, 2});
    w.tensor("iq2", GgmlType::IQ2_XXS, {512});
    w.tensor("iq1", GgmlType::IQ1_S, {256, 2});
    w.finish();
    return w;
}

} // namespace fixture
